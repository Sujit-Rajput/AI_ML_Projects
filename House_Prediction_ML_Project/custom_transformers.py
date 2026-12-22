import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer

def extract_features(input_df: pd.DataFrame) -> pd.DataFrame:
    output_df = input_df.copy()

    output_df['total_SF'] = (output_df['TotalBsmtSF'] + output_df['1stFlrSF'] + output_df['2ndFlrSF'])
    output_df['total_bathroom'] = (output_df['BsmtFullBath'] + 0.5*output_df['BsmtHalfBath'] + output_df['FullBath'] + 0.5*output_df['HalfBath'])
    output_df['total_proach_area'] = (output_df['3SsnPorch'] + output_df['EnclosedPorch'] + output_df['OpenPorchSF'] + output_df['ScreenPorch'] + output_df['WoodDeckSF'])
    output_df['house_age'] = (output_df['YrSold'] - output_df['YearBuilt'])
    output_df['house_age_remodified'] = (output_df['YrSold'] - output_df['YearRemodAdd'])
    output_df['is_house_modified'] = (output_df['YearBuilt'] != output_df['YearRemodAdd']).astype(int)
    output_df['pool_available'] = (output_df['PoolArea'] > 0).astype(int)
    output_df['Garage_available'] = (output_df['GarageArea'] > 0).astype(int)
    output_df['Fireplaces_available'] = (output_df['Fireplaces'] > 0).astype(int)

    return output_df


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
                has_outlier = (iqr > 0) and ((k < q1 - 1.5 * iqr) | (k > q3 + 1.5 * iqr)).any()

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

