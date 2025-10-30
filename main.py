import argparse
import torch
import anndata
import os
import sys
import itertools
import numpy as np
import pandas as pd
import sklearn.preprocessing as sk
import matplotlib.pyplot as plt
from numpy import random
from sklearn.metrics import *
from torch.utils.data.sampler import WeightedRandomSampler
from itertools import cycle
from sklearn.metrics import average_precision_score
from model import *

device = "cuda:0"
def parse_args():
    parser = argparse.ArgumentParser(description='feature extractor and drug name')
    parser.add_argument('--drug_name','-d',help='drug name')
    parser.add_argument('--geneset','-g',help='geneset')
    parser.add_argument('--init_seed','-s',help='init_seed',type=int)
    #
    parser.add_argument('--h_dim','-h_dim',help='h_dimension',type=int)
    parser.add_argument('--z_dim','-z_dim',help='z_dimension',type=int)
    parser.add_argument('--epoch','-ep',help='epoch',type=int)
    parser.add_argument('--mbS','-mbS',help='mbS',type=int)
    parser.add_argument('--mbT','-mbT',help='mbT',type=int)
    #
    args = parser.parse_args()
    return args

def main():
    ### initial settings
    args = parse_args()
    init_seed = args.init_seed
    random.seed(init_seed)
    np.random.seed(init_seed)
    os.environ['PYTHONHASHSEED'] = str(init_seed)
    torch.manual_seed(init_seed)
    torch.cuda.manual_seed(init_seed)
    torch.cuda.manual_seed_all(init_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    feature = args.geneset

    save_txt_path = "./results"+feature+"/result.txt"
    save_path = "./results"+feature+"/" + args.drug_name + "/" + 'seed' + str(init_seed) + "/"
    save_trace_path = "./results"+feature+"/" + args.drug_name + "/" + "trace/" + 'seed' +  str(init_seed) + "/"
    source_path = 'source_5_folds'
    target_path = 'target_5_folds'
    data_path = 'data/split'+feature+'/' + args.drug_name + '/stratified/'
    dirName = save_path + 'test/'
    if not os.path.exists(dirName):
        os.makedirs(dirName)
        print("Directory ", dirName, " Created ")

    train(args, save_txt_path, save_path, save_trace_path, data_path, source_path, target_path)

def predict_label(XTestCells, FE, predictor):
    """
    Inputs:
    :param XTestCells - X_target_test
    :param FE feature extractor model
    :param predictor - label predictor model

    Output:
        - Predicted (binary) labels (Y for input target test data)
    """

    FE.eval()
    FE.to(device)
    predictor.eval()
    predictor.to(device)

    F_xt_test = FE(XTestCells.to(device))

    yhatt_test = predictor(F_xt_test)
    return yhatt_test

def evaluate_model(savedir, XTestCells, YTestCells, FE, predictor):
    """
    Inputs:
    :param XTestCells - single cell  test data
    :param YTestCells - true class labels (binary) for single cell test data
    :param path_to_models - path to the saved models from training

    Outputs:
        - test loss
        - test accuracy (AUC)
    """
    XTestCells = XTestCells.to(device)
    YTestCells = YTestCells.to(device)
    y_predicted = predict_label(XTestCells, FE, predictor)

    # #LOSSES
    C_loss_eval = torch.nn.BCELoss()
    closs_test = C_loss_eval(y_predicted, YTestCells)
    YTestCells = YTestCells.to("cpu")
    yt_true_test = YTestCells.view(-1,1)
    yt_true_test = yt_true_test.cpu()
    y_predicted = y_predicted.cpu()
    

    print("{} and {}".format(yt_true_test,y_predicted))   # yt_true_test = binary, y_predicted = float/decimal

    # 计算ROC曲线和AUC
    fpr, tpr, _ = roc_curve(yt_true_test.detach().numpy(), y_predicted.detach().numpy())
    roc_auc = auc(fpr, tpr)

    # 绘制AUC曲线
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig(savedir, dpi=300)
    AUC_test = roc_auc_score(yt_true_test.detach().numpy(), y_predicted.detach().numpy())

    # Precision Recall
    APR_test = average_precision_score(yt_true_test.detach().numpy(), y_predicted.detach().numpy())

    return closs_test, AUC_test, APR_test, y_predicted

def roc_auc_score_trainval(y_true, y_predicted):
    # To handle the case where we only have training samples of one class
    # in our mini-batch when training since roc_auc_score 'breaks' when
    # there is only one class present in y_true:
    # ValueError: Only one class present in y_true. ROC AUC score is not defined in that case.

    # The following code is taken from
    # https://stackoverflow.com/questions/45139163/roc-auc-score-only-one-class-present-in-y-true?rq=1 #
    if len(np.unique(y_true)) == 1:
        return accuracy_score(y_true, np.rint(y_predicted))
    return roc_auc_score(y_true, y_predicted)

def train(args, save_txt_path, save_path, save_trace_path, data_path, source_path, target_path):
    ls_splits = ['split1', 'split2', 'split3','split4','split5']

    ls_mb_size = [{'mbS': args.mbS, 'mbT': args.mbT}]      # Set the batch size for the best model manually

    YGDSC = pd.read_csv("./data/split_norm/" + args.drug_name + '/' + 'Source_exprs_resp_z.'+args.drug_name+'.tsv',
                                        sep='\t', index_col=0, decimal='.')

    # threshold = YGDSC['logIC50'][YGDSC['response'] == 0].min()

    from collections import Counter
    Counter(YGDSC['response'])[0]/len(YGDSC['response'])
    Counter(YGDSC['response'])[1]/len(YGDSC['response'])
    class_sample_count = np.array([Counter(YGDSC['response'])[0]/len(YGDSC['response']),Counter(YGDSC['response'])[1]/len(YGDSC['response'])])
    for index, mbsize in enumerate(ls_mb_size):
        mbS = mbsize['mbS']
        mbT = mbsize['mbT']

        # Hard-code the values for testing and training 'best model' ##, parsed
        lr = 1e-3
        lambdvae = 0
        dropout_gen = 0.5
        dropout_mtl = dropout_gen
        dropout_dg = dropout_gen

        print("-- Parameters used: --")
        print("h_dim: {}\nz_dim: {}\nlr: {}\nepoch: {}\n".format(args.h_dim,args.z_dim,lr,args.epoch))

        print("mbS: {}\nmbT: {}\ndropout_gen: {}\ndropout_mtl: {}\ndropout_dg: {}\n".format(mbS,
                                                                                            mbT,
                                                                                            dropout_gen,
                                                                                            dropout_mtl,
                                                                                            dropout_dg))

        batch_sizes = 'mbS' + str(mbS) + '_mbT' + str(mbT)
        test_results_name = 'hdim' + str(args.h_dim) + '_zdim' + str(args.z_dim) + '_lr' + str(lr) + '_epoch' + str(args.epoch) + \
                            '_mbS' + str(args.mbS) + '_mbT' + str(args.mbT) + '_seed' + str(args.init_seed) +'.tsv'

        test_predicted_y_name = 'hdim' + str(args.h_dim) + '_zdim' + str(args.z_dim) + '_lr' + str(lr) + '_epoch' + str(
            args.epoch) + \
                            '_mbS' + str(args.mbS) + '_mbT' + str(args.mbT) + '_seed' + str(args.init_seed) + '_predicted_y.tsv'


        test_results_dir = save_path + 'test/' + batch_sizes + '/'
        dirName = test_results_dir
        if not os.path.exists(dirName):
            os.makedirs(dirName)
            print("Directory ", dirName, " Created ")
        else:
            print("Directory ", dirName, " already exists")
        test_results_file = os.path.join(test_results_dir, test_results_name)
        if os.path.isfile(test_results_file):
            os.remove(test_results_file)

        test_predicted_y_file = os.path.join(test_results_dir, test_predicted_y_name)
        if os.path.isfile(test_predicted_y_file):
            os.remove(test_predicted_y_file)

        with open(test_results_file, 'a') as f:
            f.write("-- Parameters --\n\n")
            f.write("h_dim: {}\nz_dim: {}\nlr: {}\nepoch: {}\nmbS: {}\nmbT: {}\n".format(args.h_dim,args.z_dim,lr,args.epoch,mbS,mbT))

        AUCtest_splits_total = []
        APRtest_splits_total = []
        ###

        for split in ls_splits:		# for each split

            print("\n\nReading data for {} ...\n".format(split))
            # Loading Source Data, in this model, both source and target label are binarized, the target domain labels are masked during training#
            XTrainGDSC = pd.read_csv(data_path + source_path + '/' + split + '/X_train_source.tsv',
                                        sep='\t', index_col=0, decimal='.')
            YTrainGDSC = pd.read_csv(data_path + source_path + '/' + split + '/Y_train_source.tsv',
                                        sep='\t', index_col=0, decimal='.')
            XValGDSC = pd.read_csv(data_path + source_path + '/' + split + '/X_val_source.tsv',
                                        sep='\t', index_col=0, decimal='.')
            YValGDSC = pd.read_csv(data_path + source_path + '/' + split + '/Y_val_source.tsv',
                                        sep='\t', index_col=0, decimal='.')

            # Loading Target (Single cell) Data, YTrainCells are not used during training#
            XTrainCells = pd.read_csv(data_path + target_path + '/' + split + '/X_train_target.tsv',
                                        sep='\t', index_col=0, decimal='.')
            YTrainCells = pd.read_csv(data_path + target_path + '/' + split + '/Y_train_target.tsv',
                                        sep='\t', index_col=0, decimal='.')
            XTestCells = pd.read_csv(data_path + target_path + '/' + split + '/X_test_target.tsv',
                                        sep='\t', index_col=0, decimal='.')
            YTestCells = pd.read_csv(data_path + target_path + '/' + split + '/Y_test_target.tsv',
                                        sep='\t', index_col=0, decimal='.')

            print("Data successfully read!")

        ####
            model_params = 'hdim' + str(args.h_dim) + '_zdim' + str(args.z_dim) + '_lr' + str(lr) + '_epoch' + str(args.epoch) \
                            + '_mbS' + str(mbS) + '_mbT' + str(mbT)

        ###
            # Temporarily combine Source training data and Target training data
            # to fit standard scaler on gene expression of combined training data.
            # Then, apply fitted scaler to (and transform) Source validation,
            # and Target test (e.g. normalize validation and test
            # data of source and target with respect to source and target train)
            XTrainCombined = pd.concat([XTrainGDSC, XTrainCells])

            scalerTrain = sk.StandardScaler()
            scalerTrain.fit(XTrainCombined.values)
            # N means Standardized
            XTrainGDSC_N = scalerTrain.transform(XTrainGDSC.values)
            XTrainCells_N = scalerTrain.transform(XTrainCells.values)
            XTestCells_N = scalerTrain.transform(XTestCells.values)

            TXTestCells_N = torch.FloatTensor(XTestCells_N)
            TYTestCells = torch.FloatTensor(YTestCells.values.astype(int))
            TXTestCells_N = TXTestCells_N.to(device)
            TYTestCells = TYTestCells.to(device)

            weight = 1. / class_sample_count
            #upsampling source domain training set which is unbalanced##
            samples_weight = np.array([weight[t] for t in YTrainGDSC.values])

            samples_weight = torch.from_numpy(samples_weight)
            samples_weight = samples_weight.reshape(-1) # Flatten out the weights so it's a 1-D tensor of weights
            sampler = WeightedRandomSampler(samples_weight.type('torch.DoubleTensor'), len(samples_weight), replacement=True)

            # Apply sampler on XTrainGDSC_N
            ## GDSC cell line dataset ##
            CDataset = torch.utils.data.TensorDataset(torch.FloatTensor(XTrainGDSC_N), torch.FloatTensor(YTrainGDSC.values))

            PDataset = torch.utils.data.TensorDataset(torch.FloatTensor(XTrainCells_N), torch.FloatTensor(YTrainCells.values.astype(int)))
            #upsampling source domain training set which is unbalanced##
            CLoader = torch.utils.data.DataLoader(dataset = CDataset, batch_size= mbS, shuffle=False, sampler = sampler)
            PLoader = torch.utils.data.DataLoader(dataset=PDataset, batch_size=mbT, shuffle=True)

            ##
            n_sample, IE_dim = XTrainGDSC_N.shape

            FE = FX(dropout_gen, IE_dim, args.h_dim, args.z_dim)
            

            predictor = MTLP(dropout_mtl, args.h_dim, args.z_dim)               #### Mapper
            # DG = Discriminator(dropout_dg, h_dim, z_dim)        #### Global Discriminator####
            Dec = Decoder(dropout_gen, IE_dim, args.h_dim)  #### Decoder

            FE.to(device)
            predictor.to(device)
            Dec.to(device)
            # DG.to(device)

            # feature extractor, domain adaptation and global discriminator #
            # optimizer_2 = torch.optim.Adagrad(itertools.chain(Gen.parameters(), Map.parameters(), DG.parameters()),lr = lr)
            optimizer_2 = torch.optim.Adagrad(itertools.chain(FE.parameters(), predictor.parameters()),lr = lr)

            C_loss = nn.BCELoss()
            MSE_loss = nn.MSELoss()

            l1 = []
            l2 = []
            classif = []
            L = [] # total loss
            DG_losstr = []
            DG_auctr = []
            datax = np.array([])
            all_X = np.array([])
            all_emb = np.array([])
            emb = np.array([])
            true_label = np.array([])
            all_label = np.array([])
            for it in range(args.epoch):
                epoch_cost1ls = []
                epoch_cost2ls = []
                epoch_classifls = []
                epoch_DGloss = []
                epoch_DGauc = []

                epoch_loss = []
            
                for i, data in enumerate(zip(cycle(CLoader), PLoader)):
                    DataS = data[0]
                    DataT = data[1]
                    #
                    xs = DataS[0].to(device)
                    ys = DataS[1].view(-1,1).to(device)
                    xt = DataT[0].to(device)
                    yt = DataT[1].view(-1,1).to(device)

                    FE.train()          ### Gen = EN(dropout_gen, IE_dim, h_dim, z_dim)     #### MLP or other gene feature extractor
                    predictor.train()          ### mapper
                    Dec.train()          ### decoder
                    # DG.train()           ### discriminator
                    F_xs = FE(xs)
                    # 从第6个epoch开始，开始提取target domain的特征，进行对比学习
                    if it >= 5:
                        F_xt = FE(xt)

                    yhat_xs = predictor(F_xs)
                    #classification for GDSC
                    closs = C_loss(yhat_xs, ys)
                    loss1 = closs
                    # Reconstruction loss
                    rec_xs = Dec(FE(add_binomial_noise(xs)))
                    loss1 += MSE_loss(rec_xs, xs)
                    if it >= 5:
                        # Reconstruction loss for target domain
                        rec_xt = Dec(FE(add_binomial_noise(xt)))
                        loss1 += MSE_loss(rec_xt, xt)

                    # 从第六个epoch开始，进行对比学习
                    if it >= 5:
                        if(F_xs.size(0) == F_xt.size(0)):
                            # 如果xs和xt的batch size相同, 直接进行对比学习
                            CD_loss_1 = c_triplet_loss(F_xs,F_xt)
                            CD_loss_2 = c_triplet_loss(F_xt,F_xs)
                            loss_CLIP = (CD_loss_1 + CD_loss_2) / 2
                        else:
                            # 如果xs和xt的batch size不相同, 取最小的batch进行对比学习
                            min_size = min(F_xs.size(0),F_xt.size(0))
                            if min_size == 0: continue
                            CD_loss_1 = c_triplet_loss(F_xs[0:min_size],F_xt[0:min_size])
                            CD_loss_2 = c_triplet_loss(F_xt[0:min_size],F_xs[0:min_size])
                            loss_CLIP = (CD_loss_1 + CD_loss_2) / 2
                        Loss = loss1+loss_CLIP
                    else:
                        Loss = loss1
                    ###

                    optimizer_2.zero_grad()
                    Loss.backward()
                    optimizer_2.step()

                    epoch_cost1ls.append(loss1)
                    # epoch_cost2ls.append(loss2)
                    epoch_classifls.append(closs)
                    epoch_loss.append(Loss)
                    # epoch_DGloss.append(DG_loss)

                    y_true = yt.view(-1,1)
                    y_true = y_true.cpu()

                    if it == args.epoch-1:
                        if datax.size == 0:
                            datax = xt.cpu().detach().numpy()
                            emb = F_xt.cpu().detach().numpy()
                            true_label = yt.cpu().detach().numpy()
                        else:
                            datax = np.concatenate((datax,xt.cpu().detach().numpy()),axis=0)
                            emb = np.concatenate((emb,F_xt.cpu().detach().numpy()),axis=0)
                            true_label = np.concatenate((true_label,yt.cpu().detach().numpy()),axis=0)

                l1.append(torch.mean(torch.Tensor(epoch_cost1ls)))
                l2.append(torch.mean(torch.Tensor(epoch_cost2ls)))
                classif.append(torch.mean(torch.Tensor(epoch_classifls)))
                L.append(torch.mean(torch.FloatTensor(epoch_loss)))

                # Take average across all training batches
                loss1tr_mean = l1[it]
                loss2tr_mean = l2[it]
                totlosstr_mean = L[it]

                print("\n\nEpoch: {}".format(it))
                print("(train) loss1 mean: {}".format(loss1tr_mean))
                print("(train) loss2 mean: {}".format(loss2tr_mean))
                print("(train) total loss mean: {}".format(totlosstr_mean))
                print("################totlosstr_mean={}###############".format(totlosstr_mean))

                # Write to file
                # Take avg
                save_model_to = save_trace_path + batch_sizes + '/' + model_params + '/model/'
                if not os.path.exists(save_model_to):
                    os.makedirs(save_model_to)
                    print("Directory ", save_model_to, " Created ")
    #             else:
    #                 print("Directory ", save_model_to, " already exists")
                save_best_model_to = os.path.join(save_model_to, split + '_best_model.pt')

            if all_X.size == 0:
                all_X = datax
                all_emb = emb
                all_label = true_label
            else:
                all_X = np.concatenate((all_X, datax),axis=0)
                all_emb = np.concatenate((all_emb, emb), axis=0)
                all_label = np.concatenate((all_label, true_label), axis=0)
            # import pdb;pdb.set_trace()

            ## Evaluate model ##
            print("\n\n-- Evaluation -- \n\n")
            print("TXTestCells_N shape: {}\n".format(TXTestCells_N.size()))
            print("TYTestCells shape: {}\n".format(TYTestCells.size()))
            save_best_model_to = os.path.join(save_model_to, split + '_best_model.pt')
            test_loss, test_auc, test_apr, test_predicted_y = evaluate_model(save_path+split+".png", TXTestCells_N, TYTestCells, FE, predictor)
            print("test_apr = {}\n".format(test_apr))
            print("\n\n-- Test Results --\n\n")
            print("test loss: {}".format(test_loss))
            print("test auc: {}".format(test_auc))
            print("\n ----------------- \n\n\n")
            with open(test_results_file, 'a') as f:
                f.write("-- Split {} --\n".format(split))
                f.write("Test loss: {}\t Test AUC: {}\t Test APR: {}\n\n\n".format(test_loss, test_auc, test_apr))
            AUCtest_splits_total.append(test_auc)
            APRtest_splits_total.append(test_apr)

            ## save test_predicted_y
            with open(test_predicted_y_file,'a') as p:
                TYTestCells = TYTestCells.cpu().detach().numpy()
                test_predicted_y = test_predicted_y.cpu().detach().numpy()
                for tp in range(TYTestCells.shape[0]):
                    p.write("{}\t{}\t{}\t{}\n".format(split,YTestCells.index[tp],YTestCells['response'].values[tp],test_predicted_y[tp][0]))

        ## Calculate Test set's avg AUC across different splits
        AUCtest_splits_total = np.array(AUCtest_splits_total)
        APRtest_splits_total = np.array(APRtest_splits_total)
        avgAUC = np.mean(AUCtest_splits_total)
        stdAUC = np.std(AUCtest_splits_total)
        avgAPR = np.mean(APRtest_splits_total)
        stdAPR = np.std(APRtest_splits_total)
        # import pdb;pdb.set_trace()
        adata_raw = anndata.AnnData(X=all_X)
        adata_raw.obs['response'] = all_label
        adata_emb = anndata.AnnData(X=all_emb)
        adata_emb.obs['response'] = all_label
        adata_raw.write(save_trace_path + batch_sizes + '/' + model_params + '/model/' + 'adata_raw.h5ad')
        adata_emb.write(save_trace_path + batch_sizes + '/' + model_params + '/model/' + 'adata_emb.h5ad')

        ####
        with open(test_results_file, 'a') as f:
            f.write("\n\n-- Average Test AUC --\n\n")
            f.write("Mean: {}\tStandard Deviation: {}\n".format(avgAUC, stdAUC))
            f.write("\n-- Average Test Precision Recall --\n\n")
            f.write("Mean: {}\tStandard Deviation: {}\n".format(avgAPR, stdAPR))

        with open(save_txt_path, "a") as f:
            f.write("Average Test AUC = {}; Average Test Precision Recall = {};  path = {}\n".format(avgAUC, avgAPR, test_results_file))
            f.close()
            ##


if __name__ == "__main__":
    main()