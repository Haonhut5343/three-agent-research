"""X-01 arm lgb_raw as a harness model."""
import lightgbm as lgb

NAME = "lgb_raw"
PIP = []
LGB = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=15, max_depth=4,
           bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, lambda_l2=5.0,
           seed=1001, verbose=-1)


def fit_lgb(Xi, yi, Xv, yv, cat, seed, init=(None, None), rounds=2500):
    dtr = lgb.Dataset(Xi, yi, categorical_feature=cat, init_score=init[0], free_raw_data=True)
    dva = lgb.Dataset(Xv, yv, reference=dtr, init_score=init[1])
    return lgb.train(dict(LGB, seed=seed), dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    m = fit_lgb(Xi, yi, Xv, yv, cat, seed)
    return [m.predict(Z) for Z in others], dict(best_iteration=m.best_iteration)
