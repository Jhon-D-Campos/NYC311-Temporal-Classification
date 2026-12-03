from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from src.config import NUM_FEATURES, CAT_FEATURES

def build_preprocessor():
    return ColumnTransformer([
        ('num', Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM_FEATURES),
        ('cat', Pipeline([('imputer',SimpleImputer(strategy='constant',fill_value='sin_dato')),('encode',OneHotEncoder(handle_unknown='ignore'))]),CAT_FEATURES)])
