import math
from scipy.stats import norm
import numpy as np
import pandas as pd

def woe_calc(x, target_name, var_name, ascending_f, n_threshold, p_threshold):

    # Пропуски образуют отдельный интервал.
    woe_null = x[x[var_name].isnull()]
    woe_notnull = x[x[var_name].notnull()]

    # Считаем число наблюдений и событий для каждого значения признака.
    woe = woe_notnull.groupby(var_name).agg({target_name : ['count', 'sum', 'std']})
    woe.columns = woe.columns.droplevel(level = 0)
    woe['events_rate'] = woe['sum'] / woe['count']
    woe = woe.reset_index()
    woe[var_name + '_min'] = woe[var_name]
    woe[var_name + '_max'] = woe[var_name]

    # Выбираем порядок значений для проверки монотонности.
    woe.sort_values(by = [var_name], ascending = ascending_f, inplace = True)
    woe = woe.reset_index(drop = True)


    # Объединяем интервалы до монотонного убывания доли событий.
    while True:
        break_f = True
        cnt = woe.shape[0]

        if cnt <= 1:
            break

        cur_i = 0
        next_i = 1

        while True:
            if (cnt <= 1) | (cur_i == (cnt - 1)):
                break

            cur_rate = woe['events_rate'].loc[cur_i]
            next_rate = woe['events_rate'].loc[next_i]

            if (cur_rate > next_rate):
                cur_i = next_i
                next_i = cur_i + 1
                continue
            else:
                break_f = False

                if (cur_i == 0):
                    j = next_i
                else:
                    prev_rate = woe['events_rate'].loc[cur_i - 1]
                    j = next_i

                count2 = woe['count'].loc[cur_i] + woe['count'].loc[j]
                sum2 = woe['sum'].loc[cur_i] + woe['sum'].loc[j]
                events_rate2 = (sum2 + 1.0) / count2
                std2 = math.sqrt((sum2 * (1 - 2 * events_rate2) + count2 * events_rate2**2) / (count2 - 1))

                woe.loc[j, 'count'] = count2
                woe.loc[j, 'sum'] = sum2
                woe.loc[j, 'std'] = std2
                woe.loc[j, 'events_rate'] = events_rate2

                woe.loc[j, var_name + '_min'] = min(woe[var_name + '_min'].loc[cur_i], woe[var_name + '_min'].loc[j])
                woe.loc[j, var_name + '_max'] = max(woe[var_name + '_max'].loc[cur_i], woe[var_name + '_max'].loc[j])
                woe.drop([cur_i], inplace = True)
                woe = woe.reset_index(drop = True)
                cnt = woe.shape[0]

                if (cur_i > 0):
                    cur_i = cur_i - 1
                    next_i = next_i - 1
                continue

        if (break_f == True):
            break

    # Объединяем малые интервалы и пары с высоким p-value.
    while True:
        if cnt <= 1:
            break

        pval_list = []
        count_list = []
        event_list = []
        std_list = []

        for i in woe.index:
            if i == 0:
                continue

            count_list.append(woe['count'].loc[i] + woe['count'].loc[i - 1])
            event_list.append(woe['sum'].loc[i] + woe['sum'].loc[i - 1])
            events_rate2 = (event_list[i - 1] + 1.0) / count_list[i - 1]

            std_list.append((event_list[i - 1] * (1 - 2 * events_rate2) +
                             count_list[i - 1] * events_rate2**2) / (count_list[i - 1] - 2))

            if (std_list[i - 1] > 0):
                zval = (woe['events_rate'].loc[i - 1] - woe['events_rate'].loc[i] + 0.0) / math.sqrt(std_list[i - 1] * (1.0 / woe['count'].loc[i - 1] + 1.0 / woe['count'].loc[i]))
                pval = 1 - norm.cdf(zval)
            else:
                pval = 2

            if (woe['count'].loc[i - 1] < n_threshold) | (woe['count'].loc[i] < n_threshold):
                pval = pval + 1
            pval_list.append(pval)

        if(max(pval_list) < p_threshold):
            break
        else:
            ind_max = pval_list.index(max(pval_list))
            woe.loc[ind_max, 'count'] = count_list[ind_max]
            woe.loc[ind_max, 'sum'] = event_list[ind_max]
            woe.loc[ind_max, 'std'] = std_list[ind_max] * (count_list[ind_max] - 2) / (count_list[ind_max] - 1)
            woe.loc[ind_max, 'events_rate'] = (event_list[ind_max] + 1.0) / count_list[ind_max]

            woe.loc[ind_max, var_name + '_min'] = min(woe[var_name + '_min'].loc[ind_max], woe[var_name + '_min'].loc[ind_max + 1])
            woe.loc[ind_max, var_name + '_max'] = max(woe[var_name + '_max'].loc[ind_max], woe[var_name + '_max'].loc[ind_max + 1])

            woe.drop([ind_max + 1], inplace = True)
            woe = woe.reset_index(drop = True)
            cnt = woe.shape[0]

    woe['NONEVENT'] = woe['count'] - woe['sum']
    woe.rename(columns = {var_name + '_min': 'MIN_VALUE', var_name + '_max': 'MAX_VALUE', 'sum': 'EVENT'}, inplace = True)
    woe1 = woe[['MIN_VALUE', 'MAX_VALUE', 'EVENT', 'NONEVENT']]

    # Добавляем статистику по пропускам.
    if woe_null.shape[0] > 0:
        cnt_event = 0
        cnt_nonevent = 0

        for j in woe_null.index:
            cnt_event = cnt_event + woe_null[target_name].loc[j]
            cnt_nonevent = cnt_nonevent + (1 if woe_null[target_name].loc[j] == 0 else 0)

        woe2 = pd.DataFrame({'MIN_VALUE':[np.nan], 'MAX_VALUE':[np.nan], 'EVENT':cnt_event, 'NONEVENT':cnt_nonevent})
        woe_final = pd.concat([woe1, woe2])
    else:
        woe_final = woe1

    woe_final = woe_final.reset_index(drop = True)
    woe_final['WOE'] = 0.0
    iv = 0

    for i in woe_final.index:
        woe_final.loc[i, 'WOE'] = np.log((woe_final['EVENT'].loc[i] + 0.0) / woe_final['NONEVENT'].loc[i]) - np.log((woe_final['EVENT'].sum() + 0.0) / woe_final['NONEVENT'].sum())
        iv = iv + ((woe_final['EVENT'].loc[i] + 0.0) / woe_final['EVENT'].sum() - (woe_final['NONEVENT'].loc[i] + 0.0) / woe_final['NONEVENT'].sum()) * woe_final['WOE'].loc[i]

    woe_final['IV'] = iv
    woe_final['VAR_NAME'] = var_name

    return woe_final

