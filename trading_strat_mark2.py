#!/usr/bin/env python
# coding: utf-8

# In[261]:


import pandas as pd
import numpy as np
import yfinance as yf
from arch import arch_model


def pull_import_data(ticker_list, start, end):

    A = { a :
    pd.DataFrame(yf.download(a, start=start, end=end))
      .pipe(lambda df: df.set_axis(df.columns.droplevel(1), axis=1))
      .rename_axis(None, axis=1)
    for a in ticker_list
        }
    
    FX = yf.download("AUDUSD=X", start=start,end=end)
    VIX = yf.download("^VIX", start=start,end=end)
    SPX = yf.download("^SPX", start=start,end=end)
    IEI = yf.download("IEI", start=start,end=end)
    Gold = yf.download("GLD", start=start,end=end)


    FX = pd.DataFrame(FX).pipe(lambda df: df.set_axis(df.columns.droplevel(1), axis=1)).rename_axis(None, axis=1)
    VIX = pd.DataFrame(VIX).pipe(lambda df: df.set_axis(df.columns.droplevel(1), axis=1)).rename_axis(None, axis=1)
    SPX = pd.DataFrame(SPX).pipe(lambda df: df.set_axis(df.columns.droplevel(1), axis=1)).rename_axis(None, axis=1)
    IEI = pd.DataFrame(IEI).pipe(lambda df: df.set_axis(df.columns.droplevel(1), axis=1)).rename_axis(None, axis=1)
    Gold = pd.DataFrame(Gold).pipe(lambda df: df.set_axis(df.columns.droplevel(1), axis=1)).rename_axis(None, axis=1)

    return A, FX.loc[:,"Close"], VIX, SPX, IEI, Gold

def form_trading_universe(A, SPX, IEI, Gold, FX):

    if len(A) > 0:
        
        eq_universe = pd.concat(A,
            names=["Stock Symbol","Date"]
            ).sort_index().swaplevel(0,1).loc[:,"Close"].unstack("Stock Symbol")

        dates = eq_universe.index.get_level_values("Date").unique()

        
    else:
        
        dates = SPX.index
        eq_universe = None
        

    for a in [SPX, IEI, FX, Gold]:
        dates = dates.intersection(a.index.unique())


    SPX_aligned = SPX.loc[dates, "Close"]
    IEI_aligned = IEI.loc[dates, "Close"]
    Gold_aligned = Gold.loc[dates, "Close"]


    def_universe = pd.concat(
        {"SPX": SPX_aligned, "IEI": IEI_aligned, "Gold": Gold_aligned},
        names=["Stock Symbol", "Date"]
        ).unstack("Stock Symbol")


    eq_universe = eq_universe.loc[dates].div(FX.loc[dates], axis=0)
    def_universe = def_universe.loc[dates].div(FX.loc[dates], axis=0)

    log_eq_universe = np.log(eq_universe).diff().dropna()
    log_def_universe = np.log(def_universe).diff().dropna()

    return log_eq_universe, log_def_universe

def form_regime_dataset(SPX, VIX, FX, cut_off_date):

    dates = SPX.loc[:cut_off_date,:].index.get_level_values("Date").unique()
    dates = dates.intersection(VIX.index.get_level_values("Date").unique())
    dates = dates.intersection(FX.index.unique())

    SPX_aligned = SPX.loc[dates,"Close"] / FX.loc[dates]
    log_SPX = np.log(SPX_aligned).diff().dropna()

    VIX_aligned = VIX.loc[dates,"Close"]
    log_VIX = np.log(VIX_aligned).diff().dropna()

    
    am = arch_model(
    log_SPX*1000,
    mean="Zero",
    vol="GARCH",
    p=1, q=1,
    dist="StudentsT"
    )

    res = am.fit()

    log_vol = np.log(pd.Series(res.conditional_volatility)).dropna()

    regime_dataset = pd.concat( [log_SPX, log_VIX, log_vol], axis=1 )
    regime_dataset.columns = ["log SPX", "log VIX", "log VOL"]
    
    return regime_dataset, res


    


# In[262]:


ticker_list = ["AAPL", "NVDA", "ORCL", "DIS", "GOOG", "MSFT", "WMT", "WBD", "F", "PFE", "T", "NKE", "PYPL", "BHP", "BP","AMZN"]
start = "2015-06-01"
end="2025-06-1"
cut_off_date = "2022-06-01"

A, FX, VIX, SPX, IEI, Gold = pull_import_data(ticker_list, start=start, end=end)



# In[263]:


log_eq_universe, log_def_universe = form_trading_universe(A=A, SPX=SPX, IEI=IEI, Gold=Gold, FX=FX)


# In[264]:


regime_dataset, res = form_regime_dataset(SPX=SPX, VIX=VIX, FX=FX, cut_off_date=cut_off_date)

res.params


# In[265]:


from hmmlearn.hmm import GaussianHMM
from sklearn.cluster import KMeans
from pomegranate.hmm import DenseHMM
from pomegranate.distributions import StudentT
import torch

torch.set_default_dtype(torch.float64)

HMM_input = regime_dataset.replace([np.inf, -np.inf], np.nan).dropna()
dates_HMM = HMM_input.index

HMM_input_data = torch.tensor(HMM_input.values)


# In[266]:


K = 2

km = KMeans(n_clusters=K, n_init=20, random_state=0).fit(HMM_input_data)
labels = km.labels_

means = np.vstack([HMM_input_data[labels==k].mean(axis=0) for k in range(K)])
menas = torch.tensor(means)
covars = np.vstack([HMM_input_data[labels==k].var(axis=0) for k in range(K)])
covars = torch.tensor(covars)

nu = 8

stay = 0.96
init_trans = np.full((K, K), (1 - stay) / (K - 1))
np.fill_diagonal(init_trans, stay)
init_trans = torch.tensor(init_trans)

tdists = [StudentT(dofs=nu, means=means[k], covs=covars[k], covariance_type="diag") for k in range(K)]

starts = np.full(K, 1 / K)
starts = torch.tensor(starts)


# In[267]:


HMM = DenseHMM(tdists, edges=init_trans, starts=starts,
                     max_iter=200, tol=1e-3, verbose=True)

HMM.fit(HMM_input_data[None,:,:].unsqueeze(0))

hidden_states = HMM.predict(HMM_input_data[None,:,:])[0]
post = HMM.predict_proba(HMM_input_data[None,:,:])[0]

regime_series = pd.Series(hidden_states, index=dates_HMM, name='regime')


summary = (
    pd.DataFrame({
        'log SPX': HMM_input['log SPX'],
        'log VIX': HMM_input['log VIX'],
        'log VOL': HMM_input['log VOL'],
        'regime': regime_series
    })
    .groupby('regime')
    .agg(['mean', 'std'])
)

vol_means = summary[('log VOL', 'mean')] 

ordered_states = vol_means.sort_values().index.to_list()

calm_state  = ordered_states[0]
stress_state  = ordered_states[1]

state_to_label = {
    calm_state:  "Calm",
    stress_state:  "Stress",
}


# In[268]:


print(summary)
print(torch.softmax(HMM.edges, dim=1))


# In[269]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import ListedColormap

def plot_sigma_with_regimes(
    sigma: pd.Series,
    SPX: pd.Series,
    state: pd.Series,
    state_names=("State 0", "State 1"),
    colors=("blue", "red", "green", "red"),
    title="GARCH conditional volatility with HMM regimes",
    ):

    if not isinstance(sigma, pd.Series) or not isinstance(state, pd.Series):
        raise TypeError("sigma and state must be pandas Series with a DateTime-like index.")

    df = pd.concat(
        {"sigma": sigma, "spx": SPX, "state": state},
        axis=1
    ).dropna()

    df["state"] = df["state"].astype(int)


    fig, axes = plt.subplots(nrows=1, ncols=1, figsize=(13, 5), sharex=True)
    axes = [axes]
    
    ax = axes[0]

    x = mdates.date2num(df.index.to_pydatetime())


    s = df["state"].to_numpy()
    y = df["sigma"].to_numpy()
    t = df["spx"].to_numpy()


    change = np.where(np.diff(s) != 0)[0] + 1
    bounds = np.r_[0, change, len(s)]


    for a, b in zip(bounds[:-1], bounds[1:]):
        st = int(s[a])
        ax.plot(df.index[a:b], y[a:b], color=colors[st], linewidth=1.6)
        ax.plot(df.index[a:b], t[a:b], color=colors[st+2], linewidth=1.6)

    ax.set_title(title)


    bar = s[np.newaxis, :]
    cmap = ListedColormap([colors[0], colors[1]])


    ymin, ymax = ax.get_ylim()
    strip_height = 0.06 * (ymax - ymin)
    strip_y0 = ymin - 1.2 * strip_height
    strip_y1 = ymin - 0.2 * strip_height

    ax.imshow(
        bar,
        aspect="auto",
        cmap=cmap,
        interpolation="nearest",
        extent=[x[0], x[-1], strip_y0, strip_y1],
        zorder=0,
    )

    ax.set_ylim(strip_y0, ymax)
    ax.tick_params(axis='y', labelleft=False) 

    axes[-1].xaxis.set_major_locator(mdates.AutoDateLocator())
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    plt.tight_layout()
    plt.show()


# In[270]:


A = 50 * ( np.log(pd.DataFrame(SPX).loc[:cut_off_date,"Close"]) - np.log(pd.DataFrame(SPX).loc[start,"Close"]) ) + 100


# In[271]:


plot_sigma_with_regimes(sigma=pd.Series(res.conditional_volatility),
    SPX=A,
    state=regime_series,
    state_names=("Stress", "Calm"))


# In[272]:


import numpy as np
from scipy.special import logsumexp

def hmm_filter_step(model, Y, prev_filt=None):
    
    x = torch.as_tensor(Y, dtype=torch.float64).reshape(1, -1)
    K = len(model.distributions)
    logB = torch.stack([model.distributions[k].log_probability(x)[0] for k in range(K)], dim=0)
    logA = torch.log(torch.softmax(model.edges, dim=1))

    if prev_filt is None:
        pi = torch.softmax(model.starts, dim=0)
        log_alpha_prev = torch.log(pi + 1e-30)
    else:
        prev = torch.as_tensor(prev_filt, dtype=torch.float64).reshape(-1)
        log_alpha_prev = torch.log(prev + 1e-30)

    log_alpha_t = logB + torch.logsumexp(log_alpha_prev[:, None] + logA, dim=0)
    log_alpha_t = log_alpha_t - torch.logsumexp(log_alpha_t, dim=0)

    filt_t = torch.exp(log_alpha_t).detach().cpu().numpy()
    
    return filt_t


# In[299]:


import cvxpy as cp


def backtest(log_eqs, log_defs, start_date, HMM_model, res, log_VIX, trading_cost=0.0001, mu = 0.95, window=20):

    dates = log_eqs.index
    eq_columns = log_eqs.columns
    def_columns = log_defs.columns

    n1 = len(eq_columns)
    n2 = len(def_columns)

    current_SPX = 1
    current_IEI = 1

    backward_dates = dates[dates<start_date]
    backward_log_eq_returns = log_eqs.loc[backward_dates].values
    backward_log_def_returns = log_defs.loc[backward_dates].values

    records = []

    Cov_eq = np.cov(backward_log_eq_returns[-window:,:].T)
    Cov_def = np.cov(backward_log_def_returns[-window:,:].T)
    
    forward_dates = dates[dates>=start_date]

    portfolio_log_value = 0
    total_cost = 0

    theta = res.params
    omega = float(theta["omega"])
    alpha = float(theta["alpha[1]"])
    beta = float(theta["beta[1]"])
    
    log_VIX_t = log_VIX.loc[start_date]
    log_SPX_t = log_defs.loc[start_date,"SPX"]
    vol_t = float(res.conditional_volatility.iloc[-1])
    log_vol_t = 0
    
    Y = [log_SPX_t, log_VIX_t, log_vol_t]
    filt = hmm_filter_step(HMM_model, Y)
    regime = state_to_label[filt.argmax()]

    current_weights_eq = [0] * n1
    current_weights_def = [1] + [0] * (n2 - 1)

    turnover = 0
    cost = trading_cost * turnover

    

    for date in forward_dates:

        x1 = log_eqs.loc[date,:].to_numpy()
        x2 = log_defs.loc[date,:].to_numpy()

        
        portfolio_log_change = np.log( np.exp( x1.T ) @ current_weights_eq + np.exp( x2.T ) @ current_weights_def - cost )
        portfolio_log_value += portfolio_log_change

        log_VIX_t = log_VIX[date]
        log_SPX_t = log_defs.loc[date,"SPX"]
        vol_t = np.sqrt( omega + alpha * ( (1000*log_SPX_t) ** 2) + beta * ( vol_t ** 2 ) )
        log_vol_t = np.log( vol_t )
        
        Y = [log_SPX_t, log_VIX_t, log_vol_t]

        filt = hmm_filter_step(HMM_model, Y, prev_filt=filt)
        regime = state_to_label[filt.argmax()]
        

        if regime == "Calm":

            U = 0.8

        if regime == "Stress":

            U = 0.2

        L = 1 - U

        w_eq = cp.Variable(n1)

        objective1 = cp.Minimize(
        w_eq.T @ Cov_eq @ w_eq
        )
        constraints1 = [
            cp.sum(w_eq) == U,
            w_eq >= -0.1*U,
            w_eq <= 0.8*U
        ]

        w_def = cp.Variable(n2)

        objective2 = cp.Minimize(
        w_def.T @ Cov_def @ w_def 
        )

        constraints2 = [
            cp.sum(w_def) == L,
            w_def >= -0.1*L,
            w_def <= 0.8*L
        ]

        total_cost += cost

        problem1 = cp.Problem(objective1, constraints1)
        problem1.solve()
        problem2 = cp.Problem(objective2, constraints2)
        problem2.solve()

        weights_eq = w_eq.value
        weights_def = w_def.value

        turnover = ( np.sum( np.abs( weights_eq - current_weights_eq) ) + np.sum( np.abs( weights_def - current_weights_def) ) ) * np.exp( portfolio_log_value )
        cost = trading_cost * turnover


        current_weights_eq = weights_eq
        current_weights_def = weights_def

        
        Cov_eq = mu * Cov_eq + (1-mu) * np.outer(x1,x1)
        Cov_def = mu * Cov_def + (1-mu) * np.outer(x2,x2)

        
        current_SPX *= np.exp(log_defs.loc[date,"SPX"].item())
        current_IEI *= np.exp(log_defs.loc[date,"IEI"].item())

        records.append({
            "date": date,
            "daily_log_returns": portfolio_log_change,
            "log_value": portfolio_log_value,
            "value": np.exp(portfolio_log_value),
            "SPX returns": current_SPX,
            "IEI returns": current_IEI,
            "regime": regime,
            "turnover": turnover,
            "cost": cost,
        })
    
    results = pd.DataFrame(records).set_index("date")
    return results

    

    


# In[300]:


log_VIX = np.log(VIX.loc[:,"Close"]).diff().dropna()

results = backtest(log_eqs=log_eq_universe, log_defs=log_def_universe, start_date=cut_off_date, HMM_model=HMM, res=res, log_VIX=log_VIX)

results


# In[301]:


real_vol = results["daily_log_returns"].std() * np.sqrt(252)
print("portfolio vol:", real_vol)
SPX_vol = log_def_universe.loc[:,"SPX"].std() * np.sqrt(252)
print("SPX vol:", SPX_vol)


# In[302]:


values = results.loc[:,"value"].values
PnL = values[-1] - values[0]
RoI = values[-1] / values[0] - 1
total_cost = results.loc[:,"cost"].sum()


# In[303]:


running_max = results.loc[:,"value"].cummax()
drawdown = values / running_max - 1.0
max_drawdown = drawdown.min()


# In[304]:


print("PnL:", f"{PnL:.2f}", "RoI:", f"{RoI:.2f}", "Max Drawdown:", f"{max_drawdown:.2f}", "Total cost:", f"{total_cost:.4f}" , "Sharpe ratio:", (values[-1]  - (1 + 0.04)**(3)) / (real_vol * np.sqrt(3)))


# In[ ]:




