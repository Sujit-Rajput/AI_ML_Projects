import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer

class SmartFeatureScaler(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        output_df = X.copy()
        normal_cols, skewed_cols, outlier_cols = [], [], []

        non_binary_cols = [c for c in output_df.columns if output_df[c].nunique() > 2]

        for c in non_binary_cols:
            k = output_df[c].dropna()
            if k.nunique() > 10 and abs(k.skew()) > 1.0:
                skewed_cols.append(c)
            else:
                q1, q3 = k.quantile([0.25, 0.75])
                iqr = q3 - q1
                has_outlier = (iqr > 0) and ((k < q1 - 3 * iqr) | (k > q3 + 3 * iqr)).any()

                if has_outlier:
                    outlier_cols.append(c)
                else:
                    normal_cols.append(c)

        self.ct_ = ColumnTransformer(
            transformers=[
                ("StandardScaler", StandardScaler(), normal_cols),
                ("PowerTransformer", PowerTransformer(method="yeo-johnson"), skewed_cols),
                ("RobustScaler", RobustScaler(), outlier_cols),
            ],
            remainder="passthrough",
            verbose_feature_names_out=False,
        )
        self.ct_.set_output(transform="pandas")
        self.ct_.fit(X, y)
        return self

    def transform(self, X):
        return self.ct_.transform(X)

