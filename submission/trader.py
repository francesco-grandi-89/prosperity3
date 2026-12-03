from typing import Dict, List
from datamodel import OrderDepth, TradingState, Order
import collections
from collections import defaultdict
import random
import math
from math import isnan
import copy
import numpy as np


empty_dict = {'RAINFOREST_RESIN' : 0, 'KELP' : 0, 'SQUID_INK' : 0,          "CROISSANTS": 0,
         "JAMS": 0,
         "DJEMBES": 0,
         "PICNIC_BASKET1": 0,
         "PICNIC_BASKET2": 0,
         "VOLCANIC_ROCK": 0,
         "VOLCANIC_ROCK_VOUCHER_9500": 0,
         "VOLCANIC_ROCK_VOUCHER_9750": 0,
         "VOLCANIC_ROCK_VOUCHER_10000": 0,
         "VOLCANIC_ROCK_VOUCHER_10250": 0,
            "VOLCANIC_ROCK_VOUCHER_10500": 0,
            "MAGNIFICENT_MACARONS": 0,
         }

def def_value():
    return copy.deepcopy(empty_dict)

INF = int(1e9)

class Trader:
    position = copy.deepcopy(empty_dict)
    timestamp = 0
    mx_pos_resin = 40 #Defined also below! If you change it, change it everywhere
    mx_pos_kelp  = 50
    mx_pos_ink   = 40
    POSITION_LIMIT = {'RAINFOREST_RESIN' : mx_pos_resin, 'KELP' : mx_pos_kelp, 'SQUID_INK' : mx_pos_ink,
                              "CROISSANTS": 205,
         "JAMS": 350,
         "DJEMBES": 60,
         "PICNIC_BASKET1": 60,
         "PICNIC_BASKET2": 100,
         "VOLCANIC_ROCK": 400,
         "VOLCANIC_ROCK_VOUCHER_9500": 200,
         "VOLCANIC_ROCK_VOUCHER_9750": 200,
         "VOLCANIC_ROCK_VOUCHER_10000": 200,
         "VOLCANIC_ROCK_VOUCHER_10250": 200,
         "VOLCANIC_ROCK_VOUCHER_10500": 200,
            "MAGNIFICENT_MACARONS": 75,
           }
    MM_conv_lim = 10
    volume_traded = copy.deepcopy(empty_dict)

    person_position = defaultdict(def_value)
    person_actvalof_position = defaultdict(def_value)

    cpnl = defaultdict(lambda : 0)
    kelp_cache = []
    kelp_dim = 3
    steps = 0
    day = 3 # SET TO 3 FOR PRODUCTION in round 3 and so on
    
    # Threshold times when to switch to option exercise strategy
    # These are for backtesting on prosperity
    V_sell_time = 99_000 
    V_buy_time = 98_000
    V_even_out_time = 99_000 
    V_hail_mary_trade = 99_500

    # These are for production
    V_sell_time = 998_000 
    V_buy_time = 998_000
    V_even_out_time = 999_000
    V_hail_mary_trade = 999_500
    
    # ink_cache = []
    # ink_dim = 4
    arima120_params = {
        "SQUID_INK": {"ar": -0.6, },
        "MAGNIFICENT_MACARONS": {"ar": -0.5, },
        }
    arima420_params = {
        "SQUID_INK": {"ar": np.array([-0.89183738, -0.7426771,  -0.42465174, -0.18017026]) },

        "MAGNIFICENT_MACARONS": {"ar": -0.5, },
        }
    reg_params = {
        "SQUID_INK": {"mu": 1888, 
                      "theta": 0.01, 
                      "sigma": 1.28, 
                      "slope": 0}, # 49
        "PICNIC_BASKET1": {'mu':  58605.732408290285 ,
 'theta':  0.0006402637834081219 ,
 'sigma':  4.255748210945612,
 "slope": 325,
 },
 "PICNIC_BASKET2": {'mu':  30129.645730918466 ,
 'theta':  0.0004895805300342018 ,
 'sigma':  2.5834813834556907, "slope": 174},
        "CROISSANTS": {'mu':  4265.943214867956 ,
 'theta':  0.02442367731009126 ,
 'sigma':  0.4471284941661674 ,"slope": 0},
        "JAMS": {'mu':  6535.805690375477 ,
 'theta':  0.009399563143654525 ,
 'sigma':  0.8111899055473488 , "slope": 0},
        "DJEMBES": {'mu':  13453.760574969261 ,
 'theta':  0.0015179387859823848 ,
 'sigma':  1.187241867420223 , "slope": 0},
        "VOLCANIC_ROCK": {
            'mu':  10454.819679517665 ,
 'theta':  0.0007120328727202426 ,
 'sigma':  2.2023311618843136 ,
            "slope": 143},
        "VOLCANIC_ROCK_VOUCHER_9500": {
            'mu':  955.0511898582124 ,
 'theta':  0.0007313124025516651 ,
 'sigma':  2.2150210742427952 ,
             "slope": 143},
        "VOLCANIC_ROCK_VOUCHER_9750": {
            'mu':  705.500310239989 ,
 'theta':  0.0007474843723966266 ,
 'sigma':  2.2192321780443286 ,
            "slope": 143},
        "VOLCANIC_ROCK_VOUCHER_10000": {
'mu':  458.65237556872586 ,
 'theta':  0.0016912701284682945 ,
 'sigma':  2.865717826619676 ,
             "slope": 134},
        "VOLCANIC_ROCK_VOUCHER_10250": { 
            'mu':  230.14036075690044 ,
 'theta':  0.0011935521627727163 ,
 'sigma':  0.945132130664887 ,
            "slope": 110},
        "VOLCANIC_ROCK_VOUCHER_10500": {
            'mu':  72.32884506924789 ,
 'theta':  0.0072534701991899438 ,
 'sigma':  0.32194989875984519 ,
             "slope": 33},
            "MAGNIFICENT_MACARONS": {
'mu':  728.1308474175843 ,
 'theta':  0.00030219918097594117 ,
  'sigma':  2.5871890690830126 , 'slope': 0
    }}

    price_cache = {
        "SQUID_INK": [],
        "VOLCANIC_ROCK": [],
        "VOLCANIC_ROCK_VOUCHER_9500": [],
        "VOLCANIC_ROCK_VOUCHER_9750": [],
        "VOLCANIC_ROCK_VOUCHER_10000": [],
        "VOLCANIC_ROCK_VOUCHER_10250": [],
        "VOLCANIC_ROCK_VOUCHER_10500": [],
        "PICNIC_BASKET1": [],
        "PICNIC_BASKET2": [],
        "CROISSANTS": [],
        "JAMS": [],
        "DJEMBES": [],
        "MAGNIFICENT_MACARONS": [],
    }
    price_dim = {
        "SQUID_INK": 6,
        "VOLCANIC_ROCK": 4,
        "VOLCANIC_ROCK_VOUCHER_9500": 4,
        "VOLCANIC_ROCK_VOUCHER_9750": 4,
        "VOLCANIC_ROCK_VOUCHER_10000": 4,
        "VOLCANIC_ROCK_VOUCHER_10250": 4,
        "VOLCANIC_ROCK_VOUCHER_10500": 4,
        "PICNIC_BASKET1": 4,
        "PICNIC_BASKET2": 4,
        "CROISSANTS": 4,
        "JAMS": 4,
        "DJEMBES": 4,
        "MAGNIFICENT_MACARONS": 4,
    }
    IV_fit_params = {
        "VOLCANIC_ROCK_VOUCHER_9500":  {"a": 20.08, "b": 51.85, "c": 33.21},
        "VOLCANIC_ROCK_VOUCHER_9750":  {"a": 9.19, "b": 36.08, "c": 35.03},
        "VOLCANIC_ROCK_VOUCHER_10000": {"a": 2.95, "b": 26.92, "c": 64.12},
        "VOLCANIC_ROCK_VOUCHER_10250": {"a": 0.195, "b": -4.59, "c": 66.54},
        "VOLCANIC_ROCK_VOUCHER_10500": {"a": 2.06, "b": -14.81, "c": 28.88},
    }
    # global_IV_fit_params = { "a": 0.019, "b": -0.019, "c": 0.012}
    # base_IV = 0.02
    global_IV_fit_params = { "a": 0.2, "b": -0.2, "c": 0.15}
    base_IV = 0.2
    IV = {
        "9500":0,
        "9750":0,
        "10000":0,
        "10250":0,
        "10500":0
    }
    rolling_window = 75
    sunLight_trend = 0
    last_CSR = 50

    
    noise_cache = []
    noise_dim = 2
    
    forecast_cache = []
    forecast_dim = 2
    
    halflife_diff = 5
    alpha_diff = 1 - np.exp(-np.log(2)/halflife_diff)

    halflife_price = 5
    alpha_price = 1 - np.exp(-np.log(2)/halflife_price)

    halflife_price_dip = 20
    alpha_price_dip = 1 - np.exp(-np.log(2)/halflife_price_dip)
    
    begin_diff_dip = -INF
    begin_diff_bag = -INF
    begin_bag_price = -INF
    begin_dip_price = -INF

    std = 25
    acceptable_sell = {
         "KELP": 2034,
         "RAINFOREST_RESIN": 10000,
         "SQUID_INK": 1907
    }

    acceptable_buy = {
         "KELP": 2034,
         "RAINFOREST_RESIN": 10000,
         "SQUID_INK": 1907
    }

    bid_history = {
         "KELP": [2034],
         "RAINFOREST_RESIN": [10000],
         "SQUID_INK": [1907]
    }
    ask_history = {
         "KELP": [2034],
         "RAINFOREST_RESIN": [10000],
         "SQUID_INK": [1907]
    }
    price_history = {
         "KELP": [2034],
         "RAINFOREST_RESIN": [10000],
         "SQUID_INK": [],

         "CROISSANTS": [],
         "JAMS": [],
         "DJEMBES": [],
         "PICNIC_BASKET1": [],
         "PICNIC_BASKET2": [],
         "VOLCANIC_ROCK": [],
        "VOLCANIC_ROCK_VOUCHER_9500": [],
        "VOLCANIC_ROCK_VOUCHER_9750": [],
        "VOLCANIC_ROCK_VOUCHER_10000": [],
        "VOLCANIC_ROCK_VOUCHER_10250": [],
        "VOLCANIC_ROCK_VOUCHER_10500": [],

        "MAGNIFICENT_MACARONS": [],

    }

    basket1_std = 54 # 145 # changed in round 3y
    basket2_std = 14 # 72
    MM_std = 95
    cont_sell_basket1_unfill = 0
    cont_sell_basket2_unfill = 0
    cont_buy_basket1_unfill = 0
    cont_buy_basket2_unfill = 0
    cont_buy_MM_unfill = 0
    cont_sell_MM_unfill = 0
    def rolling_mean(self, product, bid=True, window=50):
        hist = self.bid_history[product] if bid else self.price_cache[product]
        if len(hist)<= window:
            rolling_mean = np.mean(hist) # np.convolve(hist, np.ones(len(hist))/hist, mode='valid')[-1]
        else:
            rolling_mean = np.convolve(hist, np.ones(window)/window, mode='valid')[-1]
        return rolling_mean
    
    def rolling_std(self, product, bid=True, window=50):
        hist = self.bid_history[product] if bid else self.price_cache[product]
        if len(hist)<= window:
            return np.std(hist)# has to be initialized according to backtesting data

        else:
            hist = np.asarray(hist)
            shape = hist.shape[0] - window + 1, window
            strides = hist.strides * 2
            windows = np.lib.stride_tricks.as_strided(hist, shape=shape, strides=strides)
            stds = np.std(windows, axis=1, ddof=0)
            return np.concatenate([np.full(window - 1, np.nan), stds])[-1]
    
    def norm_cdf(self,x):
        """Approximation of the standard normal CDF using math.erf."""
        return 0.5 * (1 + math.erf(x / np.sqrt(2)))

    def bs_price(self,S, K, T, sigma, r=0):
        if T <= 0 or S <= 0 or K <= 0 or sigma <= 0:
            return 0.0
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        return S * self.norm_cdf(d1) - K * math.exp(-r * T) * self.norm_cdf(d2)

    def compute_bs_mispricing(self,S, K, TTE, Vt, a, b, c, r=0):
        if S <= 0 or K <= 0 or TTE <= 0 or Vt <= 0:
            return np.nan
        m_t = np.log(K / S) / np.sqrt(TTE)
        fitted_iv = a + b * m_t + c * m_t**2
        self.IV[str(K)] = fitted_iv
        fair_price = self.bs_price(S, K, TTE, fitted_iv, r)
        return Vt - fair_price
    
    def get_voucher_mispricing(self, product,TTE, S, K):
        Vt = self.price_cache[product][-1]
        a = self.global_IV_fit_params["a"]
        b = self.global_IV_fit_params["b"]
        c = self.global_IV_fit_params["c"]
        mispricing = self.compute_bs_mispricing(S, K, TTE, Vt, a, b, c)
        return mispricing


    def get_acceptable_prices(self,state):
        #KELP
        if len(self.kelp_cache) == self.kelp_dim:
            self.kelp_cache.pop(0)

        _, bs_kelp = self.values_extract(collections.OrderedDict(sorted(state.order_depths['KELP'].sell_orders.items())))
        _, bb_kelp = self.values_extract(collections.OrderedDict(sorted(state.order_depths['KELP'].buy_orders.items(), reverse=True)), 1)

        self.kelp_cache.append((bs_kelp+bb_kelp)/2)

        INF = 1e9
    
        kelp_lb = -INF
        kelp_ub = INF

        if len(self.kelp_cache) == self.kelp_dim:
            kelp_lb = self.calc_next_price_kelp()-1
            kelp_ub = self.calc_next_price_kelp()+1

        #RAINFOREST_RESIN
        resin_lb = 10000
        resin_ub = 10000
        
        #SQUID_INK
        if len(self.noise_cache) == self.noise_dim:
           self.noise_cache.pop(0)
        # Sample a noise value and append (this could alternatively be done inside calc_next_price_ink)
        #The value of the variance is obtained from the ARIMA(2,0,1) model
        noise_std = np.sqrt(0.3792)
        new_noise = np.random.normal(0, noise_std)
        self.noise_cache.append(new_noise)

        acc_bid = {'RAINFOREST_RESIN' : resin_lb, 'KELP' : kelp_lb} # we want to buy at slightly below
        acc_ask = {'RAINFOREST_RESIN' : resin_ub, 'KELP' : kelp_ub} # we want to sell at slightly above

        for product in ["VOLCANIC_ROCK", "VOLCANIC_ROCK_VOUCHER_9500", "VOLCANIC_ROCK_VOUCHER_9750", "VOLCANIC_ROCK_VOUCHER_10000", "VOLCANIC_ROCK_VOUCHER_10250", "VOLCANIC_ROCK_VOUCHER_10500", "PICNIC_BASKET1", "PICNIC_BASKET2", "CROISSANTS", "JAMS", "DJEMBES", "MAGNIFICENT_MACARONS"]:
        
            if len(self.price_cache[product]) == self.price_dim[product]:
                self.price_cache[product].pop(0)
        
            _, bs = self.values_extract(collections.OrderedDict(sorted(state.order_depths[product].sell_orders.items())))
            _, bb = self.values_extract(collections.OrderedDict(sorted(state.order_depths[product].buy_orders.items(), reverse=True)), 1)

            self.price_cache[product].append((bs+bb)/2)

            lb = 1950
            ub = 2150
        
            if len(self.price_cache[product]) == self.price_dim[product]:
                p = self.calc_next_price_OU(product, self.day) if (product !="SQUID_INK" or len(self.price_cache[product])<=self.rolling_window) else self.calc_next_price_ARIMA120(product, self.day)
                lb = p-1
                ub = p+1
            acc_ask[product] = ub
            acc_bid[product] = lb
        
        product = "SQUID_INK"
        if len(self.price_cache[product]) == self.rolling_window:
            self.price_cache[product].pop(0)
    
        _, bs = self.values_extract(collections.OrderedDict(sorted(state.order_depths[product].sell_orders.items())))
        _, bb = self.values_extract(collections.OrderedDict(sorted(state.order_depths[product].buy_orders.items(), reverse=True)), 1)

        self.price_cache[product].append((bs+bb)/2)

        lb = 1950
        ub = 2150
    
        if len(self.price_cache[product]) >= self.price_dim[product]:
            # p = self.calc_next_price_OU(product, self.day) 
            # p = self.calc_next_price_ARIMA120(product, self.day)
            p = self.calc_next_price_ARIMA420(product, self.day)
            lb = p-1
            ub = p+1
        acc_ask[product] = ub
        acc_bid[product] = lb
        return acc_bid, acc_ask



    
    def calc_next_price_kelp(self):
        """
        Predicts the next mid price for KELP using the regression results on the 
        standardized mid_price_diff. It assumes that:
        - self.kelp_cache stores the previous 'lag' standardized mid_price_diff values.
        - self.diff_intercept and self.diff_coef contain the fitted regression parameters.
        - self.diff_mean and self.diff_std are the mean and standard deviation of the original mid_price_diff.
        - self.last_mid_price is the most recent mid price.
        """
        # Compute the predicted next standardized difference
        std = 0.7792076184956056
        mean = -0.0037518759379689846
        ###
        #It applies if kelp_dim = 3, i.e., if we used 3 previous mid price diff to predict the value of the current mid price diff
        intercept_diff = -0.0014323623511688472
        coef_diff = [-0.19690997, -0.54097292]
        intercept = std*intercept_diff + mean* (1. - coef_diff[0] - coef_diff[1])
        coef = [1.+coef_diff[1], coef_diff[0] - coef_diff[1], -coef_diff[0]]
        ###
        #It applies if kelp_dim = 2, i.e., if we used 2 previous mid price diff to predict the value of the current mid price diff
        #intercept_diff = -0.0010726627663676443
        #coef_diff = [-0.43699618]
        #intercept = std*intercept_diff + mean* (1. - coef_diff[0])
        #coef = [1. + coef_diff[0], -coef_diff[0]]
        ###
        nxt_price = intercept
        for i, val in enumerate(self.kelp_cache):
            nxt_price += val * coef[i]

        return int(round(nxt_price))
       
    def calc_next_price_OU(self, product, day=0):
        """
        Predict the next mid price for SQUID_INK using the Ornstein-Uhlenbeck (OU) process.
        Requires:
        - self.last_mid_price: most recent mid price
        - day = 1 for PRODUCTION
        """
        # OU parameters (from prior estimation)
        mu = self.reg_params[product]["mu"] - day * self.reg_params[product]["slope"]
        theta = self.reg_params[product]["theta"]

        # OU mean-reverting estimate
        current_price = self.price_cache[product][-1]
        next_price = current_price + theta * (mu - current_price)
        # next_price = current_price + 1 # literally just this...?

        return int(next_price)
    def calc_next_price_ARIMA120(self, product, day=0):
        """
        Predict the next mid price for SQUID_INK using the Ornstein-Uhlenbeck (OU) process.
        Requires:
        - self.last_mid_price: most recent mid price
        - day = 1 for PRODUCTION
        """
        # ARIMA parameters (from prior estimation)
        ar = self.arima120_params[product]["ar"]
        curvature = self.price_cache[product][-1] - 2*self.price_cache[product][-2] + self.price_cache[product][-3]
        next_curvature = ar*curvature

        # OU mean-reverting estimate
        current_price = self.price_cache[product][-1]
        last_price = self.price_cache[product][-2]
        next_price = 2 * current_price - last_price + next_curvature

        return int(next_price)

    def calc_next_price_ARIMA420(self, product, day=0):
        """
        Predict the next mid price using ARIMA(4,2,0) model.
        Uses 4 AR params and 2 differencing lags from price_cache.
        """
        ar_params = self.arima420_params[product]["ar"]  # Should be a list of 4 values
        prices = self.price_cache[product]

        # Ensure enough history
        if len(prices) < 6:
            raise ValueError("Not enough data for ARIMA(4,2,0) prediction (need at least 6 points)")

        # Compute second differences (Δ² y_t = y_t - 2y_{t-1} + y_{t-2})
        second_diffs = [
            prices[-i] - 2 * prices[-i - 1] + prices[-i - 2]
            for i in range(1, 5)  # Δ² y_{t-1} to Δ² y_{t-4}
        ]

        # Predict next Δ² y_t
        next_second_diff = sum(phi * diff for phi, diff in zip(ar_params, second_diffs))

        # Reconstruct predicted price:
        # y_{t+1} = 2*y_t - y_{t-1} + predicted Δ² y_t
        next_price = 2 * prices[-1] - prices[-2] + next_second_diff

        return int(next_price)

    def values_extract(self, order_dict, buy=0):
        tot_vol = 0
        best_val = -1
        mxvol = -1

        for ask, vol in order_dict.items():
            if(buy==0):
                vol *= -1
            tot_vol += vol
            if tot_vol > mxvol:
                mxvol = vol
                best_val = ask
        
        return tot_vol, best_val
    


    def compute_orders_resin(self, product, order_depth, acc_bid, acc_ask):
        orders: list[Order] = []

        osell = collections.OrderedDict(sorted(order_depth.sell_orders.items()))
        obuy = collections.OrderedDict(sorted(order_depth.buy_orders.items(), reverse=True))

        sell_vol, best_sell_pr = self.values_extract(osell)
        buy_vol, best_buy_pr = self.values_extract(obuy, 1)

        cpos = self.position[product]

        mx_with_buy = -1
        mx_pos_resin = 40 #Defined also above! If you change it, change it everywhere
        delta_pos_resin = 3
        mx_order_quantity = 50

        for ask, vol in osell.items():
            if ((ask < acc_bid) or ((self.position[product]<0) and (ask == acc_bid))) and cpos < self.POSITION_LIMIT['RAINFOREST_RESIN']:
                mx_with_buy = max(mx_with_buy, ask)
                order_for = min(-vol, self.POSITION_LIMIT['RAINFOREST_RESIN'] - cpos)
                cpos += order_for
                assert(order_for >= 0)
                orders.append(Order(product, ask, order_for))

        mprice_actual = (best_sell_pr + best_buy_pr)/2
        mprice_ours = (acc_bid+acc_ask)/2

        undercut_buy = best_buy_pr + 1
        undercut_sell = best_sell_pr - 1

        bid_pr = min(undercut_buy, acc_bid-1) # we will shift this by 1 to beat this price
        sell_pr = max(undercut_sell, acc_ask+1)

        if (cpos < self.POSITION_LIMIT['RAINFOREST_RESIN']) and (self.position[product] < 0):
            num = min(mx_order_quantity, self.POSITION_LIMIT['RAINFOREST_RESIN'] - cpos)
            orders.append(Order(product, min(undercut_buy + 1, acc_bid-1), num))
            cpos += num

        #if (cpos < self.POSITION_LIMIT['RAINFOREST_RESIN']) and (self.position[product] > 15):
        if (cpos < self.POSITION_LIMIT['RAINFOREST_RESIN']) and (self.position[product] > (mx_pos_resin - delta_pos_resin)):
            num = min(mx_order_quantity, self.POSITION_LIMIT['RAINFOREST_RESIN'] - cpos)
            orders.append(Order(product, min(undercut_buy - 1, acc_bid-1), num))
            cpos += num

        if cpos < self.POSITION_LIMIT['RAINFOREST_RESIN']:
            num = min(mx_order_quantity, self.POSITION_LIMIT['RAINFOREST_RESIN'] - cpos)
            orders.append(Order(product, bid_pr, num))
            cpos += num
        
        cpos = self.position[product]

        for bid, vol in obuy.items():
            if ((bid > acc_ask) or ((self.position[product]>0) and (bid == acc_ask))) and cpos > -self.POSITION_LIMIT['RAINFOREST_RESIN']:
                order_for = max(-vol, -self.POSITION_LIMIT['RAINFOREST_RESIN']-cpos)
                # order_for is a negative number denoting how much we will sell
                cpos += order_for
                assert(order_for <= 0)
                orders.append(Order(product, bid, order_for))

        if (cpos > -self.POSITION_LIMIT['RAINFOREST_RESIN']) and (self.position[product] > 0):
            num = max(-mx_order_quantity, -self.POSITION_LIMIT['RAINFOREST_RESIN']-cpos)
            orders.append(Order(product, max(undercut_sell-1, acc_ask+1), num))
            cpos += num

        #if (cpos > -self.POSITION_LIMIT['RAINFOREST_RESIN']) and (self.position[product] < -15):
        if (cpos > -self.POSITION_LIMIT['RAINFOREST_RESIN']) and (self.position[product] < -(mx_pos_resin - delta_pos_resin)):
            num = max(-mx_order_quantity, -self.POSITION_LIMIT['RAINFOREST_RESIN']-cpos)
            orders.append(Order(product, max(undercut_sell+1, acc_ask+1), num))
            cpos += num

        if cpos > -self.POSITION_LIMIT['RAINFOREST_RESIN']:
            num = max(-mx_order_quantity, -self.POSITION_LIMIT['RAINFOREST_RESIN']-cpos)
            orders.append(Order(product, sell_pr, num))
            cpos += num

        return orders


    def compute_orders_regression(self, product, order_depth, acc_bid, acc_ask, LIMIT):
        orders: list[Order] = []

        osell = collections.OrderedDict(sorted(order_depth.sell_orders.items()))
        obuy = collections.OrderedDict(sorted(order_depth.buy_orders.items(), reverse=True))

        sell_vol, best_sell_pr = self.values_extract(osell)
        buy_vol, best_buy_pr = self.values_extract(obuy, 1)

        cpos = self.position[product]

        for ask, vol in osell.items():
            if ((ask <= acc_bid) or ((self.position[product]<0) and (ask == acc_bid+1))) and cpos < LIMIT:
                order_for = min(-vol, LIMIT - cpos)
                cpos += order_for
                assert(order_for >= 0)
                orders.append(Order(product, ask, order_for))

        undercut_buy = best_buy_pr + 1
        undercut_sell = best_sell_pr - 1

        bid_pr = min(undercut_buy, acc_bid) # we will shift this by 1 to beat this price
        sell_pr = max(undercut_sell, acc_ask)

        if cpos < LIMIT:
            num = LIMIT - cpos
            orders.append(Order(product, bid_pr, num))
            cpos += num
        
        cpos = self.position[product]
        

        for bid, vol in obuy.items():
            if ((bid >= acc_ask) or ((self.position[product]>0) and (bid+1 == acc_ask))) and cpos > -LIMIT:
                order_for = max(-vol, -LIMIT-cpos)
                # order_for is a negative number denoting how much we will sell
                cpos += order_for
                assert(order_for <= 0)
                orders.append(Order(product, bid, order_for))

        if cpos > -LIMIT:
            num = -LIMIT-cpos
            orders.append(Order(product, sell_pr, num))
            cpos += num

        return orders
        

    def compute_orders_regression_ink(self, product, order_depth, acc_bid, acc_ask, LIMIT):
        """
        OU-based trading strategy for SQUID_INK.

        Uses Z-score based on estimated OU parameters:
        - Long when Z < -2
        - Short when Z > 2
        - Exit when |Z| < 0.5 (with dynamic flattening)

        Inputs:
          - order_depth: current market order depth.
          - acc_bid, acc_ask: initial acceptable bid/ask levels.
          - LIMIT: position limit.
        """

        orders: list[Order] = []

        window = self.rolling_window
        if len(self.price_cache[product]) < self.price_dim[product]:
            return orders
            print(f"Using OU, because len(price_cache)={len(self.price_cache[product])} < window={window}")
            # OU parameters
            # mu =  self.reg_params[product]["mu"] - self.day * self.reg_params[product]["slope"]
            # sigma = self.reg_params[product]["sigma"]
            # entry_z = self.reg_params[product]["sigma"]*5 

        # OU parameters
        mu =  self.reg_params[product]["mu"] - self.day * self.reg_params[product]["slope"]
        sigma = self.reg_params[product]["sigma"]
        print("Using ARIMA")
        # mu = self.rolling_mean(product, bid=False, window=window)
        # sigma = self.rolling_std(product, bid=False, window=window)
        entry_z = 2 # self.reg_params[product]["sigma"] * 2 # 1.0 # 1.96

        current_price = self.price_cache[product][-1]
        z_score = (current_price - mu) / sigma
        # z_score = (acc_bid - mu) / sigma
        print(f"SQUID_INK OU z-score: {z_score:.2f}, current: {current_price:.2f}")
        # if self.timestamp>580000:
        #     exit(0)

        # Z-score thresholds
        exit_z = 0.0

        position = self.position[product]

        obuy = collections.OrderedDict(sorted(order_depth.buy_orders.items(), reverse=True))
        osell = collections.OrderedDict(sorted(order_depth.sell_orders.items()))
        sell_vol, best_sell_pr = self.values_extract(osell)
        buy_vol, best_buy_pr = self.values_extract(obuy, 1)

        # Determine trading action
        if z_score > entry_z:
        # if np.abs(z_score) < entry_z:
        # if exit_z <z_score < entry_z:
            # Overvalued → short
            print(f"Short squid ink for {acc_ask}")
            for bid, vol in obuy.items():
                bid = int(bid)
                if bid >= acc_bid and position > -LIMIT:
                # if bid == best_buy_pr and position > -LIMIT:
                #if position> -LIMIT:
                    order_for = max(-vol, -LIMIT - position)
                    position += order_for
                    if order_for < 0:
                        orders.append(Order(product, bid, order_for))
                        print("Selling {order_for} Squid for {bid}")
            if position > -LIMIT:
                num = -LIMIT - position
                orders.append(Order(product, int(acc_ask), num))

        elif z_score < -entry_z:
            print(f"Long squid ink for {acc_bid}")

        # if -entry_z <z_score < -exit_z:
            # Undervalued → long
            for ask, vol in osell.items():
                ask = int(ask)
                if ask <= acc_ask and position < LIMIT:
                #if ask == best_sell_pr and position <LIMIT:
                #if position< LIMIT:
                    order_for = min(-vol, LIMIT - position)
                    position += order_for
                    if order_for > 0:
                        orders.append(Order(product, ask, order_for))
                        print("Buying {order_for} Squid for {ask}")
            if position < LIMIT:
                num = LIMIT - position
                orders.append(Order(product, int(acc_bid), num))

        elif abs(z_score) < exit_z:
            print("Z-score within exit range; flattening position.")
            # Dynamic position flattening
            if position > 0:
                # Sell to flatten
                for bid, vol in osell.items():
                    bid = int(bid)
                    if position <= 0:
                        break
                    order_for = min(position, vol)
                    position -= order_for
                    orders.append(Order(product, bid, -order_for))

            elif position < 0:
                # Buy to flatten
                for ask, vol in obuy.items():
                    ask = int(ask)
                    if position >= 0:
                        break
                    order_for = min(-position, -vol)
                    position += order_for
                    orders.append(Order(product, ask, order_for))

        else:
            print("No trading signal.")

        return orders
    


    def compute_orders_basket(self, order_depth, acc_bid, acc_ask):

        orders = {'PICNIC_BASKET1' : [], 'PICNIC_BASKET2' : [], "DJEMBES": [], "CROISSANTS": [], "JAMS": []}
        prods = ['DJEMBES', 'JAMS', 'CROISSANTS', 'PICNIC_BASKET1', "PICNIC_BASKET2"]
        osell, obuy, best_sell, best_buy, worst_sell, worst_buy, mid_price, z_score, entry_z, vol_buy, vol_sell = {},{}, {}, {}, {}, {}, {}, {}, {}, {}, {}

        for p in prods:
            osell[p] = collections.OrderedDict(sorted(order_depth[p].sell_orders.items()))
            obuy[p] = collections.OrderedDict(sorted(order_depth[p].buy_orders.items(), reverse=True))

            best_sell[p] = next(iter(osell[p]))
            best_buy[p] = next(iter(obuy[p]))

            worst_sell[p] = next(reversed(osell[p]))
            worst_buy[p] = next(reversed(obuy[p]))

            mid_price[p] = (best_sell[p] + best_buy[p])/2
            self.price_history[p].append(mid_price[p])
            # curvature = self.curvature(p, bid=False, window=1)[-1]
            # if len(self.price_history[p])>2:
            #     pred = curvature*(- 0.5)
            #     next_price = int(2*self.price_history[p][-1] - self.price_history[p][-2] + pred)
            # else:
            # if p == "CROISSANTS":
            # next_price = int(self.rolling_mean(p, bid=False, window=10))
            # self.acceptable_buy[p] = int(next_price-1)
            # self.acceptable_sell[p] = int(next_price+1)
            # mu = self.rolling_mean(p, bid=False, window=10)
            # sigma = self.rolling_std(p, bid=False, window=10)
            # else:
            self.acceptable_buy[p] = acc_bid[p]
            self.acceptable_sell[p] = acc_ask[p]
            mu = self.reg_params[p]["mu"] - self.day * self.reg_params[p]["slope"]
            sigma = self.reg_params[p]["sigma"]
            z_score[p] = -(mu - self.price_history[p][-1])/(sigma)
            entry_z[p] = 5 * self.reg_params[p]["sigma"]
            vol_buy[p], vol_sell[p] = 0, 0
            for price, vol in obuy[p].items():
                vol_buy[p] += vol 
                if vol_buy[p] >= self.POSITION_LIMIT[p]/10:
                    break
            for price, vol in osell[p].items():
                vol_sell[p] += -vol 
                if vol_sell[p] >= self.POSITION_LIMIT[p]/10:
                    break

        p_constituents1 =  mid_price['JAMS']*3 + mid_price['CROISSANTS']*6 + mid_price['DJEMBES']*1 # + 500
        p_constituents2 = mid_price['JAMS']*2 + mid_price['CROISSANTS']*4
        deviation1 = mid_price['PICNIC_BASKET1'] - p_constituents1 + 100#- 200 # changed between rounds
        deviation2 = mid_price['PICNIC_BASKET2'] - p_constituents2 -140#- 130#+ 30 # changed between rounds
        deviation_between_baskets = mid_price["PICNIC_BASKET1"] - 1*mid_price["JAMS"] - 2*mid_price["CROISSANTS"] - 3*mid_price["DJEMBES"] - mid_price["PICNIC_BASKET2"] - mid_price["DJEMBES"]

        trade_at1 = self.basket1_std * 0.5
        trade_at2 = self.basket2_std * 0.5
        buy1 = deviation1>trade_at1 # or deviation
        sell1 = deviation1<-trade_at1
        buy2 = deviation2>trade_at2 
        sell2 = deviation2<-trade_at2

        if self.position['PICNIC_BASKET1'] == self.POSITION_LIMIT['PICNIC_BASKET1']:
            self.cont_buy_basket1_unfill = 0
        if self.position['PICNIC_BASKET1'] == -self.POSITION_LIMIT['PICNIC_BASKET1']:
            self.cont_sell_basket1_unfill = 0
        if self.position['PICNIC_BASKET2'] == self.POSITION_LIMIT['PICNIC_BASKET2']:
            self.cont_buy_basket2_unfill = 0
        if self.position['PICNIC_BASKET2'] == -self.POSITION_LIMIT['PICNIC_BASKET2']:
            self.cont_sell_basket2_unfill = 0

        # First basket


        pb1_pos = self.position["PICNIC_BASKET1"]
        pb1_neg = self.position["PICNIC_BASKET1"]
        pb2_pos = self.position["PICNIC_BASKET2"]
        pb2_neg = self.position["PICNIC_BASKET2"]
        if buy1:
            vol = self.position['PICNIC_BASKET1'] +self.POSITION_LIMIT['PICNIC_BASKET1']
            self.cont_buy_basket1_unfill = 0 # no need to buy rn
            assert(vol >= 0)
            if vol > 0:
                orders['PICNIC_BASKET1'].append(Order('PICNIC_BASKET1',worst_buy['PICNIC_BASKET1'], -vol)) 
                self.cont_sell_basket1_unfill += 2
                pb1_neg -= vol
                # uku_pos += vol
        elif sell1:
            vol = self.POSITION_LIMIT['PICNIC_BASKET1'] -self.position['PICNIC_BASKET1']
            self.cont_sell_basket1_unfill = 0 # no need to sell rn
            assert(vol >= 0)
            if vol > 0:
                orders['PICNIC_BASKET1'].append(Order('PICNIC_BASKET1', worst_sell['PICNIC_BASKET1'], vol))
                self.cont_buy_basket1_unfill += 2
                pb1_pos += vol

    # Second basket


        pb1_pos = self.position["PICNIC_BASKET1"]
        pb1_neg = self.position["PICNIC_BASKET1"]
        pb2_pos = self.position["PICNIC_BASKET2"]
        pb2_neg = self.position["PICNIC_BASKET2"]
        if buy2:
            vol = self.position['PICNIC_BASKET2'] + self.POSITION_LIMIT['PICNIC_BASKET2']
            self.cont_buy_basket2_unfill = 0 # no need to buy rn
            assert(vol >= 0)
            if vol > 0:
                orders['PICNIC_BASKET2'].append(Order('PICNIC_BASKET2', worst_buy['PICNIC_BASKET2'], -vol)) 
                self.cont_sell_basket2_unfill += 2
                pb2_neg -= vol
                # uku_pos += vol
        elif sell2:
            vol = self.POSITION_LIMIT['PICNIC_BASKET2'] - self.position['PICNIC_BASKET2']
            self.cont_sell_basket2_unfill = 0 # no need to sell rn
            assert(vol >= 0)
            if vol > 0:
                orders['PICNIC_BASKET2'].append(Order('PICNIC_BASKET2', worst_sell['PICNIC_BASKET2'], vol))
                self.cont_buy_basket2_unfill += 2
                pb2_pos += vol
        
        # Directional trading
        exit_z = 0.0
        directional = False
        if directional:
            for p in prods:
                    if len(osell[p])==0 or len(obuy[p])==0:
                            continue
                    if p == "PICNIC_BASKET1" or p == "PICNIC_BASKET2":# or p =="CROISSANTS":
                        continue
                    position = self.position[p]
                    LIMIT = self.POSITION_LIMIT[p]

                    # Determine trading action
                    if z_score[p] > entry_z[p]:
                        print(f"Short {p}")
                    # if -entry_z <z_score < -exit_z:
                        # Overvalued → short furthest out of the money option
                        for bid, vol in obuy[p].items():
                            bid = int(bid)
                            if bid >= acc_bid[p] and position > -LIMIT:
                            # if bid >= best_buy[p] and position > -LIMIT:
                                order_for = max(-vol, -LIMIT - position)
                                position += order_for
                                if order_for < 0:
                                    orders[p].append(Order(p, bid, order_for))
                        if position > -LIMIT:
                            num = -LIMIT - position
                            orders[p].append(Order(p, int(acc_bid[p]), num))
                    if z_score[p]< -entry_z[p]:
                        print(f"Long {p}")
                    # elif exit_z <z_score < entry_z:
                        # Undervalued → long furthes in the money option

                        if len(osell[p])==0 or len(obuy[p])==0:
                            continue
                        for ask, vol in osell[p].items():
                            ask = int(ask)
                            if ask <= acc_ask[p] and position < LIMIT:
                            # if ask <= best_sell[p] and position < LIMIT:
                                order_for = min(-vol, LIMIT - position)
                                position += order_for
                                if order_for > 0:
                                    orders[p].append(Order(p, ask, order_for))
                        if position < LIMIT:
                            num = LIMIT - position
                            orders[p].append(Order(p, int(acc_ask[p]), num))

                    if abs(z_score[p]) < exit_z:
                        print("Z-score within exit range; flattening position.")
                        # Dynamic position flattening
                        if position > 0:
                            # Sell to flatten
                            # osell = collections.OrderedDict(sorted(order_depth.buy_orders.items(), reverse=True))
                            for bid, vol in osell[p].items():
                                bid = int(bid)
                                if position <= 0:
                                    break
                                order_for = min(position, vol)
                                position -= order_for
                                orders[p].append(Order(p, bid, -order_for))

                        elif position < 0:
                            # Buy to flatten
                            # obuy = collections.OrderedDict(sorted(order_depth.sell_orders.items()))
                            for ask, vol in obuy[p].items():
                                ask = int(ask)
                                if position >= 0:
                                    break
                                order_for = min(-position, -vol)
                                position += order_for
                                orders[p].append(Order(p, ask, order_for))

        # Market making
        MM = False
        if MM:
            for p in prods:

                if p == 'PICNIC_BASKET1':
                    continue
                elif p == 'PICNIC_BASKET2': 
                    continue
                # elif p == "DJEMBES" or p == "JAMS":
                #     continue
                else:
                    long_pos = self.position[p] if self.position[p]>0 else 0
                    short_pos = self.position[p]if self.position[p]<0 else 0
                entry_z = 0.5
                if z_score[p] < entry_z:
                    buy = self.acceptable_buy[p]
                    sell = self.acceptable_sell[p]
                    undercut_buy = best_buy[p] + 1
                    undercut_sell = best_sell[p] - 1

                    bid = min(undercut_buy, buy) # we will shift this by 1 to beat this price
                    ask = max(undercut_sell, sell)
                    LIMIT = self.POSITION_LIMIT[p]

                    if long_pos < LIMIT:
                        num = LIMIT - long_pos
                        orders[p].append(Order(p, bid, num))
                        long_pos +=num
                        print("BUY", str(num) + "x", bid)
                    if short_pos > -LIMIT:
                        num = -LIMIT - short_pos
                        orders[p].append(Order(p, ask, num))
                        short_pos +=num
                        print("SELL", str(num) + "x", ask)
        return orders
        # return result
    def compute_orders_regression_VR(self, order_depth, acc_bid, acc_ask, LIMIT):
        """
        OU-based trading strategy for VOLCANIC_ROCK.

        Uses Z-score based on estimated OU parameters:
        - Long when Z < -2
        - Short when Z > 2
        - Exit when |Z| < 0.5 (with dynamic flattening)

        Inputs:
          - order_depth: current market order depth.
          - acc_bid, acc_ask: initial acceptable bid/ask levels.
          - LIMIT: position limit.
        """
        ts = self.timestamp
        orders = {
        "VOLCANIC_ROCK": [],
        "VOLCANIC_ROCK_VOUCHER_9500": [],
        "VOLCANIC_ROCK_VOUCHER_9750": [],
        "VOLCANIC_ROCK_VOUCHER_10000": [],
        "VOLCANIC_ROCK_VOUCHER_10250": [],
        "VOLCANIC_ROCK_VOUCHER_10500": []
        }
        prods = [
            "VOLCANIC_ROCK",
        "VOLCANIC_ROCK_VOUCHER_9500",
        "VOLCANIC_ROCK_VOUCHER_9750",
        "VOLCANIC_ROCK_VOUCHER_10000",
        "VOLCANIC_ROCK_VOUCHER_10250",
        "VOLCANIC_ROCK_VOUCHER_10500"

        ]
        Strikes = {
        "VOLCANIC_ROCK_VOUCHER_9500": 9500,
        "VOLCANIC_ROCK_VOUCHER_9750": 9750,
        "VOLCANIC_ROCK_VOUCHER_10000": 10000,
        "VOLCANIC_ROCK_VOUCHER_10250": 10250,
        "VOLCANIC_ROCK_VOUCHER_10500": 10500

        }

        otm, itm = {}, {}
        # prods = {"VOLCANIC_ROCK"}

        osell, obuy, best_sell, best_buy, worst_sell, worst_buy, mid_price, z_score, entry_z, vol_buy, vol_sell = {},{}, {}, {}, {}, {}, {}, {}, {}, {}, {}
        for p in prods:
            osell[p] = collections.OrderedDict(sorted(order_depth[p].sell_orders.items()))
            obuy[p] = collections.OrderedDict(sorted(order_depth[p].buy_orders.items(), reverse=True))
            if len(osell[p])==0 or len(obuy[p])==0:
                continue

            best_sell[p] = next(iter(osell[p]))
            best_buy[p] = next(iter(obuy[p]))

            worst_sell[p] = next(reversed(osell[p]))
            worst_buy[p] = next(reversed(obuy[p]))

            mid_price[p] = (best_sell[p] + best_buy[p])/2
            self.price_history[p].append(mid_price[p])

            self.acceptable_buy[p] = acc_ask[p]
            self.acceptable_sell[p] = acc_bid[p]
            # OU parameters
            mu =  self.reg_params[p]["mu"] - self.day * self.reg_params[p]["slope"]
            sigma = self.reg_params[p]["sigma"]
            current_price = mid_price[p]
            z_score[p] = (current_price - mu) /sigma 
            entry_z[p] = 2* sigma
            if p == "VOLCANIC_ROCK":
                z_score[p] = (current_price - mu) /sigma 
                entry_z[p] = 2*sigma
            else:
                mispricing = self.get_voucher_mispricing(p, 7 - self.day, mid_price["VOLCANIC_ROCK"], Strikes[p])
                z_score[p] = -mispricing
                entry_z[p] = 0.1

            print(f"Z score {p}:", z_score[p])
            # Z-score thresholds
            exit_z = 0.1
            vol_buy[p], vol_sell[p] = 0, 0
            for price, vol in obuy[p].items():
                vol_buy[p] += vol 
                if vol_buy[p] >= self.POSITION_LIMIT[p]/10:
                    break
            for price, vol in osell[p].items():
                vol_sell[p] += -vol 
                if vol_sell[p] >= self.POSITION_LIMIT[p]/10:
                    break
        for p in prods:
            if p != "VOLCANIC_ROCK" and not (len(osell["VOLCANIC_ROCK"])==0 or len(obuy["VOLCANIC_ROCK"])==0):
                itm[p] = mid_price["VOLCANIC_ROCK"] - Strikes[p] 

                otm[p] = mid_price["VOLCANIC_ROCK"] - Strikes[p] 
                    
        
        if len(otm.values()) > 0:
            furthest_otm = min(otm, key=otm.get)
            furthest_itm = max(otm, key=otm.get)
        average_IV = sum(self.IV.values()) / len(self.IV)
        print("Average IV", average_IV)
        high_vol = average_IV > self.base_IV # not only trading on BS mispricing but also being long volatility (mean reversal)

        # Trading on individual signals
        for p in prods:
            if len(self.price_cache[p]) < self.price_dim[p]:
                continue
            if len(osell[p]) == 0 or len(obuy[p])==0:
                continue
            position = self.position[p]
            LIMIT = self.POSITION_LIMIT[p]

            # Determine trading action
            if z_score[p] > entry_z[p] or not high_vol:
                # Overvalued → short
                print("Short VULCANIC_ROCK")
                for bid, vol in obuy[p].items():
                    bid = int(bid)
                    if bid >= acc_bid[p] and position > -LIMIT:
                        order_for = max(-vol, -LIMIT - position)
                        position += order_for
                        if order_for < 0:
                            orders[p].append(Order(p, bid, order_for))
                if position > -LIMIT:
                    num = -LIMIT - position
                    orders[p].append(Order(p, int(acc_bid[p]), num))

            elif z_score[p] < -entry_z[p] or high_vol:

                # Undervalued → long
                print("Long VULCANIC_ROCK")
                for ask, vol in osell[p].items():
                    ask = int(ask)
                    if ask <= acc_ask[p] and position < LIMIT:
                        order_for = min(-vol, LIMIT - position)
                        position += order_for
                        if order_for > 0:
                            orders[p].append(Order(p, ask, order_for))
                if position < LIMIT:
                    num = LIMIT - position
                    orders[p].append(Order(p, int(acc_ask[p]), num))

            elif abs(z_score[p]) < exit_z:
                print("Z-score within exit range; flattening position.")
                # Dynamic position flattening
                if position > 0:
                    # Sell to flatten
                    for bid, vol in osell[p].items():
                        bid = int(bid)
                        if position <= 0:
                            break
                        order_for = min(position, vol)
                        position -= order_for
                        orders[p].append(Order(p, bid, -order_for))

                elif position < 0:
                    # Buy to flatten
                    for ask, vol in obuy[p].items():
                        ask = int(ask)
                        if position >= 0:
                            break
                        order_for = min(-position, -vol)
                        position += order_for
                        orders[p].append(Order(p, ask, order_for))

            else:
                print("No individual trading signal.")
        
        # SELLING OTM and BUYING ITM options close to exercise
        # NO NEED TO DO THIS BECAUSE NO EXPIRY
        # for p in prods:
        #         position = self.position[p]
        #         LIMIT = self.POSITION_LIMIT[p]
        #         if p == "VOLCANIC_ROCK":
        #             continue
        #         if Strikes[p] == 10000 and self.timestamp>self.V_even_out_time and self.timestamp < self.V_hail_mary_trade:
        #             # Exiting ATM options completely to not risk losing money on small swings
        #             if position > 0:
        #                 # Sell to flatten
        #                 print("Selling ATM options to flatten out.")
        #                 for bid, vol in obuy[p].items():
        #                     bid = int(bid)
        #                     if position <= 0:
        #                         break
        #                     order_for = min(position, vol)
        #                     position -= order_for
        #                     print(f"Ordering {-order_for} {p} for {bid}, current position {position}")
        #                     orders[p].append(Order(p, bid, -order_for))

        #             elif position < 0:
        #                 print("Buying ATM options to flatten out.")
        #                 # Buy to flatten
        #                 for ask, vol in osell[p].items():
        #                     ask = int(ask)
        #                     if position >= 0:
        #                         break
        #                     order_for = min(-position, -vol)
        #                     position += order_for

        #                     print(f"Ordering {order_for} {p} for {ask}, current position {position}")
        #                     orders[p].append(Order(p, ask, order_for))
        #         elif Strikes[p] > 10000 and self.timestamp>self.V_sell_time:
        #             # Selling OTM options
        #             if position > -LIMIT:
        #                 print("Selling OTM options for exercise")
        #                 for bid, vol in obuy[p].items():
        #                     bid = int(bid)
        #                     order_for = min(position+LIMIT, vol)
        #                     position -= order_for
        #                     orders[p].append(Order(p, bid, -order_for))
        #         elif Strikes[p] < 10000 and self.timestamp>self.V_buy_time:
        #             # Buying ITM options
        #             if position < LIMIT:
        #                 print("Buying ITM options for exercise")
        #                 for ask, vol in osell[p].items():
        #                     ask = int(ask)
        #                     order_for = min(LIMIT-position, -vol)
        #                     position += order_for
        #                     orders[p].append(Order(p, ask, order_for))

        # # Final hail mary at the money trade
        # if self.timestamp >= self.V_hail_mary_trade:
        #     for p in prods:
        #         if p == "VOLCANIC_ROCK":
        #             continue
        #         position = self.position[p]
        #         if Strikes[p] == 10000:
        #             if mid_price["VOLCANIC_ROCK"] < 9950:
        #                 if position < LIMIT:
        #                     print("Buying ATM options for exercise")
        #                     for ask, vol in osell[p].items():
        #                         ask = int(ask)
        #                         order_for = min(LIMIT-position, -vol)
        #                         position += order_for
        #                         orders[p].append(Order(p, ask, order_for))
        #             elif mid_price["VOLCANIC_ROCK"] > 10050:
        #                 if position > -LIMIT:
        #                     print("Selling ATM options for exercise")
        #                     for bid, vol in obuy[p].items():
        #                         bid = int(bid)
        #                         order_for = min(position+LIMIT, vol)
        #                         position -= order_for
        #                         orders[p].append(Order(p, bid, -order_for))

        return orders

    def compute_orders_MM(self, state: TradingState, acc_bid, acc_ask):
        if self.timestamp == 100000:
            pass
            # exit(0)
        orders: list[Order] = []
        conversions = 0
        product = "MAGNIFICENT_MACARONS"
        if len(self.price_cache[product]) < self.price_dim[product]:
            return orders, conversions
        LIMIT = self.POSITION_LIMIT[product]
        order_depth = state.order_depths
        conv_obs = state.observations.conversionObservations["MAGNIFICENT_MACARONS"]
        osell, obuy, best_sell, best_buy, worst_sell, worst_buy, mid_price, sugar_z_score, entry_z, vol_buy, vol_sell = {},{}, {}, {}, {}, {}, {}, {}, {}, {}, {}
        p = product
        osell[p] = collections.OrderedDict(sorted(order_depth[p].sell_orders.items()))
        obuy[p] = collections.OrderedDict(sorted(order_depth[p].buy_orders.items(), reverse=True))

        best_sell[p] = next(iter(osell[p]))
        best_buy[p] = next(iter(obuy[p]))
        next_price = self.calc_next_price_ARIMA120(product,self.day)
        acc_bid = int(next_price-1)
        acc_ask = int(next_price+1)

        worst_sell[p] = next(reversed(osell[p]))
        worst_buy[p] = next(reversed(obuy[p]))

        mid_price[p] = (best_sell[p] + best_buy[p])/2
        self.price_history[p].append(mid_price[p])

        self.acceptable_buy[p] = acc_bid
        self.acceptable_sell[p] = acc_ask

        sugar_beta = 3.1788495378171726 
        sugar_spread_mean = -1.6# 0.4054079968001141 
        sugar_spread_std = 80 # 49.42297649076401
        sugar_z_score = (mid_price[p] - sugar_beta*conv_obs.sugarPrice - sugar_spread_mean)/sugar_spread_std 


          
        sun_beta = 10.26041578406351
        sun_spread_mean = 7.015249072202144
        sun_spread_std = 77.76360624694529
        sun_z_score = (mid_price[p] - sun_beta*conv_obs.sunlightIndex - sun_spread_mean)/sun_spread_std 
        CSR_entry = conv_obs.sunlightIndex < 45  and self.sunLight_trend < 0.05# panic buying expected
        self.sunLight_trend =  conv_obs.sunlightIndex- self.last_CSR
        self.last_CSR = conv_obs.sunlightIndex
        CSR_exit = (conv_obs.sunlightIndex < 45 and self.sunLight_trend > 0.05)

        eff_pc_bid = conv_obs.bidPrice - conv_obs.exportTariff - conv_obs.transportFees
        eff_pc_ask = conv_obs.askPrice - conv_obs.importTariff + conv_obs.transportFees

        convert_buy = (eff_pc_ask - best_sell[p]) < 1 # 2
        convert_sell = (eff_pc_bid - best_buy[p]) > -6# -8
        print(eff_pc_bid - best_buy[p])

        thresh = 0.2
        print("Should convert sell: ", convert_sell, "Should convert buy: ", convert_buy)
        buy1 = sugar_z_score > thresh and not CSR_entry# or CSR_exit # or sun_z_score > thresh
        sell1 = sugar_z_score < -thresh or CSR_entry # or sun_z_score < -thresh
        deviation = mid_price[p] - 15 * conv_obs.sugarPrice + 2300
        # deviation = mid_price[p] - 12 * conv_obs.sugarPrice + 1700
        
        # trade_at1 = self.MM_std * .2
        # buy1 = deviation>trade_at1 and not CSR_entry or CSR_exit
        # sell1 = deviation<-trade_at1 or CSR_entry 
        if buy1 and sell1:
            buy1, sell1 = False, True
        print("MM sugar zscore: ", sugar_z_score)
        if CSR_entry:
            print("Panic buying due to CSR < 50: ", CSR_entry)



        if self.position[p] == self.POSITION_LIMIT[p]:
            self.cont_buy_MM_unfill = 0
        if self.position[p] == -self.POSITION_LIMIT[p]:
            self.cont_sell_MM_unfill = 0



        pb1_pos = self.position[p]
        pb1_neg = self.position[p]
        # Trading on the island
        if buy1:# and not convert_sell:
            vol = self.position[p] + LIMIT
            self.cont_buy_MM_unfill = 0 # no need to buy rn
            assert(vol >= 0)
            if vol > 0:
                orders.append(Order(p,best_buy[p], -vol)) 
                self.cont_sell_MM_unfill += 2
                pb1_neg -= vol
                print(f"Selling {vol} {p} for {best_buy[p]}")
            # for bid, vol in obuy[p].items():
            #         bid = int(bid)
            #         if bid >= acc_bid and self.position[p] > -LIMIT:
            #             order_for = max(-vol, -LIMIT - self.position[p])
            #             pb1_neg += order_for
            #             if order_for < 0:
            #                 orders.append(Order(p, bid, order_for))
        elif (sell1) and not convert_buy:
            # if CSR_entry:
            #     vol = self.POSITION_LIMIT[p] -self.position[p]
            # else:
            vol = -self.position[p]
            self.cont_sell_MM_unfill = 0 # no need to sell rn
            # if vol <0:
            #     print(vol, self.position[p])
            #     exit(0)
            # assert(vol >= 0)
            if vol > 0:
                orders.append(Order(p, best_sell[p], vol))
                self.cont_buy_MM_unfill += 2
                pb1_pos += vol
                print(f"Buying {vol} {p} for {best_sell[p]}")
                # exit(0)
            # for ask, vol in osell[p].items():
            #         ask = int(ask)
            #         if ask <= acc_ask and self.position[p] < LIMIT:
            #             order_for = min(-vol, LIMIT - self.position[p])
            #             pb1_pos += order_for
            #             if order_for > 0:
            #                 orders.append(Order(p, ask, order_for))
        
        # realizing PnL with pristine cuisine
        # if tariffs are decent, to reduce storage fees
        if pb1_pos > 0 and (convert_sell and CSR_entry) or (convert_sell and self.timestamp>998_000):#  and buy1):
            conversions = -min(pb1_pos,10)
        if pb1_neg < 0 and (convert_buy and sell1 and self.timestamp > 998_000):
            conversions = min(-pb1_neg,10)
        if conversions != 0:
            print("Attempting conversion", conversions)

        return orders, conversions


    def compute_orders(self, state, product, order_depth, acc_bid, acc_ask):
        if product == "RAINFOREST_RESIN":
            return self.compute_orders_resin(product, order_depth, acc_bid[product], acc_ask[product])
        if product == "KELP":
            return self.compute_orders_regression(product, order_depth, acc_bid[product], acc_ask[product], self.POSITION_LIMIT[product])
        if product == "SQUID_INK":
            return self.compute_orders_regression_ink(product, order_depth, acc_bid[product], acc_ask[product], self.POSITION_LIMIT[product])
        if product == "PICNIC_BASKET1" or product == "PICNIC_BASKET2":
            return self.compute_orders_basket(order_depth, acc_bid, acc_ask)
        if product == "VOLCANIC_ROCK":
            return self.compute_orders_regression_VR(order_depth, acc_bid, acc_ask, self.POSITION_LIMIT[product])
        
    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        """
        Only method required. It takes all buy and sell orders for all symbols as an input,
        and outputs a list of orders to be sent
        """


        # Initialize the method output dict as an empty dict
        # if self.timestamp == 100000:
        #     exit(0)
        conversions = 0
        result = {'RAINFOREST_RESIN' : [], 'KELP' : [], 'SQUID_INK' : [],
         "CROISSANTS": [],
         "JAMS": [],
         "DJEMBES": [],
         "PICNIC_BASKET1": [],
         "PICNIC_BASKET2": [],
         "VOLCANIC_ROCK": [],
            "VOLCANIC_ROCK_VOUCHER_9500": [],
            "VOLCANIC_ROCK_VOUCHER_9750": [],
            "VOLCANIC_ROCK_VOUCHER_10000": [],
            "VOLCANIC_ROCK_VOUCHER_10250": [],
            "VOLCANIC_ROCK_VOUCHER_10500": [],
            "MAGNIFICENT_MACARONS":[]

                  }

        # Iterate over all the keys (the available products) contained in the order dephts
        for key, val in state.position.items():
            self.position[key] = val
        for key, val in self.position.items():
            if key =="MAGNIFICENT_MACARONS":
                print(f'{key} position: {val}')
        # if self.timestamp>20000:
        #     exit(0)

        self.timestamp = state.timestamp
        acc_bid, acc_ask = self.get_acceptable_prices(state)
        self.steps += 1

#        for product in state.market_trades.keys():
#            for trade in state.market_trades[product]:
#                if trade.buyer == trade.seller:
#                    continue
#                self.person_position[trade.buyer][product] = 1.5
#                self.person_position[trade.seller][product] = -1.5
#                self.person_actvalof_position[trade.buyer][product] += trade.quantity
#                self.person_actvalof_position[trade.seller][product] += -trade.quantity

        orders, conversions = self.compute_orders_MM(state,acc_bid,acc_ask)
        result["MAGNIFICENT_MACARONS"] = orders
        for product in ['RAINFOREST_RESIN', 'KELP', 'SQUID_INK']:
        # for product in ["SQUID_INK"]:
        # # for product in ["RAINFOREST_RESIN", "KELP"]:
            order_depth: OrderDepth = state.order_depths[product]
            orders = self.compute_orders(state,product, order_depth, acc_bid, acc_ask)
            result[product] += orders

        basket_orders = self.compute_orders(state,"PICNIC_BASKET1", state.order_depths, acc_bid, acc_ask)
        for p, order in basket_orders.items():
                # print(f'Will trade {order}')
                result[p]+=order
        VR_orders = self.compute_orders(state,"VOLCANIC_ROCK", state.order_depths, acc_bid, acc_ask)
        for p, order in VR_orders.items():
                # print(f'Will trade {order}')
                result[p]+=order

        for product in state.own_trades.keys():
            for trade in state.own_trades[product]:
                if trade.timestamp != state.timestamp-100:
                    continue
                # print(f'We are trading {product}, {trade.buyer}, {trade.seller}, {trade.quantity}, {trade.price}')
                self.volume_traded[product] += abs(trade.quantity)
                if trade.buyer == "SUBMISSION":
                    self.cpnl[product] -= trade.quantity * trade.price
                else:
                    self.cpnl[product] += trade.quantity * trade.price


        for product, val in state.position.items():
            if product == "MAGNIFICENT_MACARONS":
                self.cpnl[product] -= self.position[product] * 0.1 if self.position[product] > 0 else 0
                if self.timestamp == 999_900: used_conversions = -self.position[product]
                else: used_conversions = conversions # if abs(self.position[product]) >= abs(conversions) else 0
                
                if used_conversions > 0:
                    eff_price = state.observations.conversionObservations[product].askPrice - state.observations.conversionObservations[product].importTariff + state.observations.conversionObservations[product].transportFees
                    self.cpnl[product] -=used_conversions *eff_price
                elif used_conversions < 0:
                    eff_price = state.observations.conversionObservations[product].bidPrice - state.observations.conversionObservations[product].exportTariff - state.observations.conversionObservations[product].transportFees
                    self.cpnl[product] -=used_conversions * eff_price
                self.position[product] += used_conversions

        totpnl = 0

        for product in state.order_depths.keys():
            settled_pnl = 0
            try:
                best_sell = min(state.order_depths[product].sell_orders.keys())
                best_buy = max(state.order_depths[product].buy_orders.keys())
                mid_price = (best_sell + best_buy) / 2
                settled_pnl = self.position[product] * mid_price
                if product == "MAGNIFICENT_MACARONS":
                    print("settled pnl: ", settled_pnl)
                totpnl += settled_pnl + self.cpnl[product]
                # print(f"For product {product}, {settled_pnl + self.cpnl[product]}, {(settled_pnl+self.cpnl[product])/(self.volume_traded[product]+1e-20)}")
            except:
                pass


        # print( "Settled pnl", settled_pnl, "Trader pnl", self.cpnl["MAGNIFICENT_MACARONS"])
        print(f"Timestamp {self.timestamp}, Total PNL ended up being {totpnl}")
        # print(f'Will trade {result}')
        print("End transmission")
        
        traderData = "SAMPLE" # String value holding Trader state data required. It will be delivered as TradingState.traderData on next execution.
        
                
        return result, conversions, traderData

