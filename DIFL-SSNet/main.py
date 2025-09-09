from data import *
from os.path import join
from net import *
from lib import *
from loss import *
from easydl import *
from utils import *
import datetime
from tqdm import tqdm

if is_in_notebook():
    from tqdm import tqdm_notebook as tqdm
from torch import optim, nn
import torch
from torch.utils.tensorboard import SummaryWriter
import torch.backends.cudnn as cudnn
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE

import matplotlib
import matplotlib.pyplot as plt



matplotlib.use('module://backend_interagg')

cudnn.benchmark = True
cudnn.deterministic = True

seed_everything()

output_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
now = datetime.datetime.now().strftime('%b%d_%H-%M-%S')

log_dir = f'{args.log.root_dir}/{now}'

logger = SummaryWriter(log_dir)

with open(join(log_dir, 'config.yaml'), 'w') as f:
    f.write(yaml.dump(save_config))


class TotalNet(nn.Module):
    def __init__(self):
        super(TotalNet, self).__init__()
        self.fe1 = FE1(input_channels=50, num_hidden=64, embedding_dimension=8).to(output_device)
        self.sn = Selector_Network(input_channels=50, num_hidden=16).to(output_device)
        self.classifier = CLS(64, args.data.dataset.num_classes)
        self.discriminator = AdversarialNetwork(64)


totalNet = TotalNet()
fe1 = totalNet.fe1.train(True).to(output_device)
sn = totalNet.sn.train(True).to(output_device)
classifier = totalNet.classifier.train(True).to(output_device)
discriminator = totalNet.discriminator.train(True).to(output_device)


if args.test.test_only:
    assert os.path.exists(args.test.resume_file)
    data = torch.load(open(args.test.resume_file, 'rb'))
    fe1.load_state_dict(data['fe1'])
    classifier.load_state_dict(data['classifier'])
    discriminator.load_state_dict(data['discriminator'])

    counters = [AccuracyCounter() for x in range(len(source_classes))]

    with TrainingModeManager([fe1, classifier], train=False) as mgr, \
            Accumulator(['feature', 'predict_prob', 'label','feature1','label_source'
                         ]) as target_accumulator, \
            torch.no_grad():

        for i, ((im_source, label_source), (im, label)) in enumerate(tqdm(zip(source_test_dl, target_test_dl), desc='testing ')):

            im = im.to(torch.float32).to(output_device)
            label = label.long().to(output_device)
            feature = fe1.forward(im)
            feature, predict_p = classifier.forward(feature)
            predict_prob = F.softmax(predict_p, dim=-1)


            im_source = im_source.to(torch.float32).to(output_device)
            label_source = label_source.long().to(output_device)
            feature1 = fe1.forward(im_source)
            feature1, predict_p1 = classifier.forward(feature1)
            predict_prob1 = F.softmax(predict_p1, dim=-1)

            for name in target_accumulator.names:
                globals()[name] = variable_to_numpy(globals()[name])

            target_accumulator.updateData(globals())

    for x in target_accumulator:
        globals()[x] = target_accumulator[x]


    counters = [AccuracyCounter() for x in range(len(source_classes))]

    for (each_predict_prob, each_label) in zip(predict_prob, label):
            counters[each_label].Ntotal += 1.0
            each_pred_id = np.argmax(each_predict_prob)
            if each_pred_id == each_label:
                counters[each_label].Ncorrect += 1.0


    acc_tests = [x.reportAccuracy() for x in counters if not np.isnan(x.reportAccuracy())]
    acc_test = torch.ones(1, 1) * np.mean(acc_tests)
    print(f'test accuracy is {acc_test.item()}')

    exit(0)

# ===================optimizer
scheduler = lambda step, initial_lr: inverseDecaySheduler(step, initial_lr, gamma=10, power=0.75, max_iter=50000)
optimizer_fe1 = OptimWithSheduler(
    optim.SGD(fe1.parameters(), lr=args.train.lr / 10.0, weight_decay=args.train.weight_decay,
              momentum=args.train.momentum, nesterov=True),
    scheduler)
optimizer_cls = OptimWithSheduler(
    optim.SGD(classifier.parameters(), lr=args.train.lr, weight_decay=args.train.weight_decay,
              momentum=args.train.momentum, nesterov=True),
    scheduler)

optimizer_discriminator = OptimWithSheduler(
    optim.SGD(discriminator.parameters(), lr=args.train.lr, weight_decay=args.train.weight_decay,
              momentum=args.train.momentum, nesterov=True),
    scheduler)
optimizer_sn = OptimWithSheduler(
    optim.SGD(sn.parameters(), lr=args.train.lr , weight_decay=args.train.weight_decay,
              momentum=args.train.momentum, nesterov=True),
    scheduler)
loss_list =[]
ce_loss_list = []
adv_loss_list = []
con_loss_list = []
set2set_margin_loss = TripletLoss()

accuracy_source_list = []
accuracy_target_list = []


accuracy_source_list1 = []
accuracy_target_list1 = []

global_step = 0
best_acc = 0

total_steps = tqdm(range(args.train.min_step), desc='global step')
epoch_id = 0

while global_step < args.train.min_step:

    iters = tqdm(zip(source_train_dl, target_train_dl), desc=f'epoch {epoch_id} ',
                 total=min(len(source_train_dl), len(target_train_dl)))
    epoch_id += 1
    epoch_loss = 0
    ce_cpu_epoch = 0
    adv_cpu_epoch = 0
    con_cpu_epoch = 0

    for i, ((im_source, label_source), (im_target, label_target)) in enumerate(iters):

        lambd_discrim = get_lambda_discriminator(i /1724)

        save_label_target = label_target  # for debug usage

        label_source = label_source.to(output_device)
        label_target = label_target.to(output_device)
        label_target = torch.zeros_like(label_target)

        # =========================forward pass
        im_source = im_source.to(torch.float32).to(output_device)  # 将输入数据转换为与权重参数相同的数据类型
        im_target = im_target.to(torch.float32).to(output_device)  # 将输入数据转换为与权重参数相同的数据类型


        fc1_s = fe1.forward(im_source)
        fc1_t = fe1.forward(im_target)


        fc1_s,  predict_prob_s = classifier.forward(fc1_s)
        fc1_t,  predict_prob_t = classifier.forward(fc1_t)

        predict_prob_source = F.softmax(predict_prob_s, dim=-1)
        predict_prob_target = F.softmax(predict_prob_t, dim=-1)


        domain_prob_discriminator_source = discriminator.forward(fc1_s, lambd_discrim)
        domain_prob_discriminator_target = discriminator.forward(fc1_t, lambd_discrim)


        accuracy_source = torch.mean(domain_prob_discriminator_source).float().detach().cpu()
        accuracy_target = torch.mean(domain_prob_discriminator_target).float().detach().cpu()

        accuracy_source_list.append(accuracy_source)
        accuracy_target_list.append(accuracy_target)

        # ==============================compute loss
        adv_loss = torch.zeros(1, 1).to(output_device)
        ce = torch.zeros(1, 1).to(output_device)
        set2set_loss = torch.zeros(1, 1).to(output_device)
        act_loss = torch.zeros(1, 1).to(output_device)
        pseudo_cls_loss = torch.zeros(1, 1).to(output_device)
        reg_sel_loss = torch.zeros(1, 1).to(output_device)
        all_intra_mix_loss = torch.zeros(1, 1).to(output_device)

        entropy_loss = torch.sum(Entropy(predict_prob_target))
        msoftmax = predict_prob_target.mean(dim=0)
        entropy_loss -= torch.sum(-msoftmax * torch.log(msoftmax + 1e-5))
        reg_sel_loss = entropy_loss

        # ==================== activation_rates
        activation_logits = sn(im_source)
        activation_hard = F.gumbel_softmax(activation_logits, tau=1-lambd_discrim+1e-5, hard=True)

        act_loss = entropy(activation_logits[:,1], lamda=10.0)

        activation_rates = activation_hard[:, 1]
        activation_rates = activation_rates.unsqueeze(1)

        # ===================== set2set_loss
        set2set_loss = set2set_margin_loss.forward(fc1_s.detach(), fc1_t.detach(), activation_rates)

        # ===================== adv_loss
        tmp = grad_reverse(activation_rates, lambd_discrim)*nn.BCELoss(reduction='none')(domain_prob_discriminator_source,
                                                                 torch.ones_like(domain_prob_discriminator_source))

        adv_loss += torch.mean(tmp, dim=0, keepdim=True)
        tmp = nn.BCELoss(reduction='none')(domain_prob_discriminator_target,
                                                                 torch.zeros_like(domain_prob_discriminator_target))
        adv_loss += torch.mean(tmp, dim=0, keepdim=True)

        # ===================== pseudo_cls_loss
        target_logits_softmax = predict_prob_target.detach()
        max_probs, target_pseudo_labels = torch.max(target_logits_softmax, dim=-1)
        pseudo_mask = max_probs.ge(args.pseudo_threshold).float()
        target_soft_pseudolabels = torch.softmax(predict_prob_t.detach() / (0.05 * (1 - lambd_discrim + 1e-5)), dim=-1)

        pseudo_cls_loss = (soft_cross_entropy(predict_prob_target, target_soft_pseudolabels, reduction='none').sum(
            1) * pseudo_mask).mean()


        # ============================= Intra-Domain adaptation.

        intra_source_mixed, label_i_src_a, label_i_src_b, lam_src, index_src = mixup_data(im_source, label_source)
        intra_target_mixed, label_i_tgt_a, label_i_tgt_b, lam_tgt, index_tgt = mixup_data(im_target, target_soft_pseudolabels)


        preds_Intra_mix_adapt_src = fe1.forward(intra_source_mixed)
        preds_Intra_mix_adapt_tgt = fe1.forward(intra_target_mixed)

        preds_Intra_mix_adapt_src,  preds_Intra_mix_src = classifier.forward(preds_Intra_mix_adapt_src)
        preds_Intra_mix_adapt_tgt,  preds_Intra_mix_tgt = classifier.forward(preds_Intra_mix_adapt_tgt)

        preds_Intra_mix_src1 = F.softmax(predict_prob_s, dim=-1)
        preds_Intra_mix_tgt1 = F.softmax(predict_prob_t, dim=-1)

        intra_mix_cls_loss_src = (CrossEntropyLabelSmooth(num_classes=args.data.dataset.num_classes, epsilon=0.2, size_average=False)(
            preds_Intra_mix_src, label_i_src_a) * lam_src * activation_rates.detach() * activation_rates[
                                      index_src].detach()).mean() + \
                                 (CrossEntropyLabelSmooth(num_classes=args.data.dataset.num_classes, epsilon=0.2, size_average=False)(
                                     preds_Intra_mix_src, label_i_src_b) * (1.0 - lam_src) * activation_rates.detach() *
                                  activation_rates[index_src].detach()).mean()
        intra_mix_cls_loss_tgt = (soft_cross_entropy(F.softmax(preds_Intra_mix_tgt),
                                                     (label_i_tgt_a * lam_tgt) + label_i_tgt_b * (1.0 - lam_tgt),
                                                     reduction='none').sum(1) * pseudo_mask * pseudo_mask[
                                      index_tgt]).mean()

        intra_mixup_cls_loss = intra_mix_cls_loss_src + intra_mix_cls_loss_tgt

        intra_mix_source_discrim_logits = discriminator.forward(preds_Intra_mix_adapt_src, lambd_discrim)
        intra_mix_target_discrim_logits = discriminator.forward(preds_Intra_mix_adapt_tgt, lambd_discrim)


        accuracy_source1 = torch.mean(domain_prob_discriminator_source).float().detach().cpu()
        accuracy_target1 = torch.mean(domain_prob_discriminator_target).float().detach().cpu()

        accuracy_source_list1.append(accuracy_source1)
        accuracy_target_list1.append(accuracy_target1)

        tmp1 = grad_reverse(activation_rates, lambd_discrim)*nn.BCELoss(reduction='none')(intra_mix_source_discrim_logits,
                                                                 torch.ones_like(intra_mix_source_discrim_logits))
        intra_mix_source_adv_loss = torch.mean(tmp1, dim=0, keepdim=True)
        tmp2 = grad_reverse(activation_rates, lambd_discrim)*nn.BCELoss(reduction='none')(intra_mix_target_discrim_logits,
                                                                 torch.zeros_like(intra_mix_target_discrim_logits))
        intra_mix_target_adv_loss = torch.mean(tmp2, dim=0, keepdim=True)

        intra_mixup_dom_loss = intra_mix_source_adv_loss + intra_mix_target_adv_loss
        all_intra_mix_loss = intra_mixup_cls_loss + 0.7*intra_mixup_dom_loss



        # ============================== cross entropy loss
        label_source = label_source.long()  # 将标签转换为长整型
        label_target = label_target.long()  # 将标签转换为长整型
        ce = CrossEntropyLabelSmooth(num_classes=args.data.dataset.num_classes, epsilon=0.2, size_average=False)(predict_prob_s, label_source)
        ce = torch.mean(ce, dim=0, keepdim=True)


        with OptimizerManager(
                [ optimizer_fe1,optimizer_cls,optimizer_discriminator,optimizer_sn]):

            loss = ce + 2*adv_loss + 1*set2set_loss + 1*pseudo_cls_loss + all_intra_mix_loss + 0.01*act_loss + 0.001*reg_sel_loss

            loss.backward()

        global_step += 1
        total_steps.update()

        if global_step % args.log.log_interval == 0:
            counter = AccuracyCounter()
            counter.addOneBatch(variable_to_numpy(one_hot(label_source, len(source_classes))),
                                variable_to_numpy(predict_prob_source))
            acc_train = torch.tensor([counter.reportAccuracy()]).to(output_device)
            logger.add_scalar('adv_loss', adv_loss, global_step)
            logger.add_scalar('ce', ce, global_step)
            logger.add_scalar('set2set_loss', set2set_loss, global_step)
            logger.add_scalar('acc_train', acc_train, global_step)
            logger.add_scalar('pseudo_cls_loss', pseudo_cls_loss, global_step)
            logger.add_scalar('all_intra_mix_loss', all_intra_mix_loss, global_step)
            logger.add_scalar('act_loss', act_loss, global_step)
            logger.add_scalar('reg_sel_loss', reg_sel_loss, global_step)

        if global_step % args.test.test_interval == 0:

            counters = [AccuracyCounter() for x in range(len(source_classes))]

            with TrainingModeManager([fe1 ,classifier],
                                     train=False) as mgr, \
                    Accumulator(['feature', 'predict_prob', 'label' ]) as target_accumulator, \
                    torch.no_grad():

                for i, (im, label) in enumerate(tqdm(source_test_dl, desc='testing ')):
                    im = im.to(torch.float32).to(output_device)
                    label = label.long().to(output_device)

                    feature = fe1(im)
                    feature, predict_p = classifier.forward(feature)
                    predict_prob = F.softmax(predict_p, dim=-1)

                    for name in target_accumulator.names:
                        globals()[name] = variable_to_numpy(globals()[name])

                    target_accumulator.updateData(globals())

            for x in target_accumulator:
                globals()[x] = target_accumulator[x]

            counters = [AccuracyCounter() for x in range(len(source_classes))]

            for (each_predict_prob, each_label) in zip(predict_prob, label,):
                    counters[each_label].Ntotal += 1.0
                    each_pred_id = np.argmax(each_predict_prob)
                    if each_pred_id == each_label:
                        counters[each_label].Ncorrect += 1.0

            acc_tests = [x.reportAccuracy() for x in counters if not np.isnan(x.reportAccuracy())]
            acc_test = torch.ones(1, 1) * np.mean(acc_tests)

            print(acc_tests)

            logger.add_scalar('acc_test', acc_test, global_step)
            clear_output()

            data = {
                'fe1': fe1.state_dict(),
                'classifier': classifier.state_dict(),
                'discriminator': discriminator.state_dict() if not isinstance(discriminator, Nonsense) else 1.0,
                'sn': sn.state_dict(),
            }

            if acc_test > best_acc:
                best_acc = acc_test
                with open(join(log_dir, 'best.pkl'), 'wb') as f:
                    torch.save(data, f)

            with open(join(log_dir, 'current.pkl'), 'wb') as f:
                torch.save(data, f)
