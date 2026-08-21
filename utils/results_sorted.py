import numpy as np
import pandas as pd

def result_of_per_iter(results):
    data_name_list = list(results.keys())
    iterations = list(results[data_name_list[0]].keys())
    metric_name_list = list(results[data_name_list[0]][iterations[0]].keys())
    #print(data_name_list)
    #print(iterations)
    #print(metric_name_list)
    for iteration in iterations:
        print(f"--iter{iteration}--")
        for class_name in data_name_list:
            print(f"{class_name:15} : "
                  f"I-AUROC: {round(results[class_name][iteration]['I_AUROC'], 4):<8} "
                  f"P-AUROC: {round(results[class_name][iteration]['P_AUROC'], 4):<8} "
                  f"P-AP:    {round(results[class_name][iteration]['P_AP'], 4):<8} "
                  f"P-PRO:   {round(results[class_name][iteration]['P_PRO'], 4):<8}")

        print(f"{'Mean':15} : "
              f"I-AUROC: {round(np.array([results[name][iteration]['I_AUROC'] for name in data_name_list]).mean(), 4):<8} "
              f"P-AUROC: {round(np.array([results[name][iteration]['P_AUROC'] for name in data_name_list]).mean(), 4):<8} "
              f"P-AP:    {round(np.array([results[name][iteration]['P_AP'] for name in data_name_list]).mean(), 4):<8} "
              f"P-PRO:   {round(np.array([results[name][iteration]['P_PRO'] for name in data_name_list]).mean(), 4):<8}")

def result_best_iter(results, metric='mean'):
    data_name_list = list(results.keys())
    iterations = list(results[data_name_list[0]].keys())
    metric_name_list = list(results[data_name_list[0]][iterations[0]].keys())
    best_metric = 0; best_iter = None
    for iteration in iterations:
        mean_I_AUROC = np.array([results[name][iteration]['I_AUROC'] for name in data_name_list]).mean()
        mean_P_AUROC = np.array([results[name][iteration]['P_AUROC'] for name in data_name_list]).mean()
        mean_P_AP = np.array([results[name][iteration]['P_AP'] for name in data_name_list]).mean()
        mean_P_PRO = np.array([results[name][iteration]['P_PRO'] for name in data_name_list]).mean()
        mean_M_mean  = (mean_I_AUROC + mean_P_AUROC + mean_P_AP + mean_P_PRO) / 4
        if metric == 'mean':
            #print(iteration, mean_M_mean, best_metric)
            if mean_M_mean > best_metric:
                best_metric = mean_M_mean
                best_iter = iteration
        elif metric == 'I_AUROC':
            if mean_I_AUROC > best_metric:
                best_metric = mean_I_AUROC
                best_iter = iteration
        elif metric == 'P_AUROC':
            if mean_P_AUROC > best_metric:
                best_metric = mean_P_AUROC
                best_iter = iteration
        elif metric == 'P_AP':
            if mean_P_AP > best_metric:
                best_metric = mean_P_AP
                best_iter = iteration
        elif metric == 'P_PRO':
            if mean_P_PRO > best_metric:
                best_metric = mean_P_PRO
                best_iter = iteration
        else:
            raise NotImplementedError
    print(f"\nbest iteration: {best_iter}")
    for class_name in data_name_list:
        print(f"{class_name:15} : "
              f"I-AUROC: {round(results[class_name][best_iter]['I_AUROC'], 4):<8} "
              f"P-AUROC: {round(results[class_name][best_iter]['P_AUROC'], 4):<8} "
              f"P-AP:    {round(results[class_name][best_iter]['P_AP'], 4):<8} "
              f"P-PRO:   {round(results[class_name][best_iter]['P_PRO'], 4):<8}")
    print(f"{'Mean':15} : "
          f"I-AUROC: {round(np.array([results[name][best_iter]['I_AUROC'] for name in data_name_list]).mean(), 4):<8} "
          f"P-AUROC: {round(np.array([results[name][best_iter]['P_AUROC'] for name in data_name_list]).mean(), 4):<8} "
          f"P-AP:    {round(np.array([results[name][best_iter]['P_AP'] for name in data_name_list]).mean(), 4):<8} "
          f"P-PRO:   {round(np.array([results[name][best_iter]['P_PRO'] for name in data_name_list]).mean(), 4):<8}")

def result_best_iter_for_per_class(results, metric='mean'):
    print()
    data_name_list = list(results.keys())
    iterations = list(results[data_name_list[0]].keys())
    metric_name_list = list(results[data_name_list[0]][iterations[0]].keys())
    total_I_AUROC = 0; total_P_AUROC = 0; total_P_AP = 0; total_P_PRO = 0
    for name in data_name_list:
        best_metric = 0; best_iter = None
        for iteration in  list(results[name].keys()):
            I_AUROC = results[name][iteration]['I_AUROC']
            P_AUROC = results[name][iteration]['P_AUROC']
            P_AP = results[name][iteration]['P_AP']
            P_PRO = results[name][iteration]['P_PRO']
            M_mean = (I_AUROC + P_AUROC + P_AP + P_PRO) / 4
            if metric == 'mean':
                # print(iteration, mean_M_mean, best_metric)
                if M_mean > best_metric:
                    best_metric = M_mean
                    best_iter = iteration
            elif metric == 'I_AUROC':
                if I_AUROC > best_metric:
                    best_metric = I_AUROC
                    best_iter = iteration
            elif metric == 'P_AUROC':
                if P_AUROC > best_metric:
                    best_metric = P_AUROC
                    best_iter = iteration
            elif metric == 'P_AP':
                if P_AP > best_metric:
                    best_metric = P_AP
                    best_iter = iteration
            elif metric == 'P_PRO':
                if P_PRO > best_metric:
                    best_metric = P_PRO
                    best_iter = iteration
            else:
                raise NotImplementedError
        print(f"{name:15} best iteration--{best_iter} : "
              f"I-AUROC: {round(results[name][best_iter]['I_AUROC'], 4):<8} "
              f"P-AUROC: {round(results[name][best_iter]['P_AUROC'], 4):<8} "
              f"P-AP:    {round(results[name][best_iter]['P_AP'], 4):<8} "
              f"P-PRO:   {round(results[name][best_iter]['P_PRO'], 4):<8}")
        total_I_AUROC += results[name][best_iter]['I_AUROC']; total_P_AUROC += results[name][best_iter]['P_AUROC'];
        total_P_AP += results[name][best_iter]['P_AP']; total_P_PRO += results[name][best_iter]['P_PRO']
    print(f"{'Mean':36} : "
          f"I-AUROC: {round(total_I_AUROC / len(data_name_list), 4):<8} "
          f"P-AUROC: {round(total_P_AUROC / len(data_name_list), 4):<8} "
          f"P-AP:    {round(total_P_AP / len(data_name_list), 4):<8} "
          f"P-PRO:   {round(total_P_PRO / len(data_name_list), 4):<8}")
