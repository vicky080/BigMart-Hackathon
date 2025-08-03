#!/usr/bin/env python
# coding: utf-8

# Loading libraries
print ("Loading libraries")
# For data manipulations
import pandas as pd
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.4f}'.format)
import numpy as np
# For data visualizations
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from plotly.offline import init_notebook_mode
init_notebook_mode(connected=True)
import plotly.graph_objects as go
# To ignore warnings 
import warnings
warnings.filterwarnings("ignore")
# For modeling
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import ElasticNet
import lightgbm as lgb
# For hyperparamter optimization
import optuna


# Reading the required datasets
print ("Reading the required datasets")
train_df = pd.read_csv("train_v9rqX0R.csv")
test_df = pd.read_csv("test_AbJTz2l.csv")
submit_df = pd.read_csv("sample_submission_8RXa3c6.csv")
print(f"Train df shape:{train_df.shape}")
print(f"Test df shape:{test_df.shape}")
print (f"submission df shape:{submit_df.shape}")
print (train_df.head(3))
print (test_df.head(3))
print (submit_df.head(3))


# # EDA on train data and Model decision making
print ("Perfomring EDA on train data to clean and add features")
# ## Missing values
print (f'Brief of null values in train data: {train_df.isnull().sum()/train_df.shape[0]}')
print (f'Brief of null values in train data: {test_df.isnull().sum()/train_df.shape[0]}')

# Note:There are only null values for item weight, outlet size. There are no null values for any other column
# ## Missing value treatment
print ("Performing missing value treatment on item weight, outlet size")       

# Item_Weight & Outlet_Size have missing values. We will impute them mean values. So Item_weight to be filled with item mean and Outlet_Size with outlet mean size

# ### Item_Weight

# Compute mean weight per Item_Identifier from train
item_weight_mean = train_df.groupby('Item_Identifier')['Item_Weight'].transform('mean')

# Fill missing values in train using group mean
train_df['Item_Weight'] = train_df['Item_Weight'].fillna(item_weight_mean)

# For test, create mapping dictionary from train means
item_weight_map = train_df.groupby('Item_Identifier')['Item_Weight'].mean().to_dict()

# Fill missing values in test using mapping
test_df['Item_Weight'] = test_df['Item_Weight'].fillna(test_df['Item_Identifier'].map(item_weight_map))

# Fill any remaining NaNs with overall median
overall_median_weight = train_df['Item_Weight'].median()
train_df['Item_Weight'] = train_df['Item_Weight'].fillna(overall_median_weight)
test_df['Item_Weight'] = test_df['Item_Weight'].fillna(overall_median_weight)

# ### Outlet_Size

# Compute mode size per Outlet_Type
outlet_size_mode = train_df.groupby('Outlet_Type')['Outlet_Size'].agg(lambda x: x.mode()[0])

# in train
train_df['Outlet_Size'] = train_df.apply(lambda x: outlet_size_mode[x['Outlet_Type']] if pd.isnull(x['Outlet_Size']) else x['Outlet_Size'],axis=1)

# in test
test_df['Outlet_Size'] = test_df.apply(lambda x: outlet_size_mode[x['Outlet_Type']] if pd.isnull(x['Outlet_Size']) else x['Outlet_Size'],axis=1)

print (f'Check of null values in train data: {train_df.isnull().sum()/train_df.shape[0]}')
print (f'Check of null values in train data: {test_df.isnull().sum()/train_df.shape[0]}')

# ## Decision on choice of model

# - As we see that the sales is rightly skewed in the training data set, we will have to choose our model appropriately. The linear (here multiple) regression model could not be could fit for this data and we will have to approach it with some transformation. However we can use tree based models without any transformation.
# 
# - I will perform two level modeling here; firstly a linear regression model by log transforming the data and Light GBM model without transformation
# 
# - In tree based model, chossing lightGBM out of all available options becuase. Ligtgbm is faster and memory efficient and this feature will help during hyperparameter tuning as well, Can handle categorical variables without encoding and provides better accuracy in case we go for encoding.
# 
# - Below is the approach I will follow based on this:
#      1. Perform feature engineering based on profiling each and every independent variable during EDA 
#      2. Train Linear Regression on log-transformed target to capture linear trends.
#      3. Train LightGBM on raw target to capture non-linear interactions.
#      4. Compare RMSE on validation set.
#      5. Choose the model with better Private Leaderboard performance for final submission.
# 

# ## Adding log-transformed target for Linear Regression
print ("Adding log-transformed target for Linear Regression")
train_df['Item_Outlet_Sales_Log'] = np.log1p(train_df['Item_Outlet_Sales'])

# Note: Now with this transformation we have more normally distributed target data 
# ## Profiling for Categorical columns
# Note: We have following categorical columns: Item_Identifier, Item_Fat_content, Item_Type, Outlier_Identifier_Outlier_Yer, Outlier_Size, Outlier_Location_Type.We need to think what impact each of these indpendent varaibles can have on including them in the model. Also understand possibility of adding engineered feature

print (train_df.columns)

categorical_cols = ['Item_Identifier', 'Item_Fat_Content', 'Item_Type','Outlet_Identifier','Outlet_Establishment_Year', 'Outlet_Size', 'Outlet_Location_Type','Outlet_Type']


# ### Item & Outlet Indetifier 

# #### Check if no duplicates on Item-outlier combination exists and create a key combining both

duplicates_check = train_df.groupby(['Item_Identifier', 'Outlet_Identifier']).size().reset_index(name='Count')
# pair more than 1 count is a duplicate
multi_records = duplicates_check[duplicates_check['Count'] > 1]
print (multi_records.shape)

# No pair duplicated
# #### Create unique key for train and test

train_df['Item_Outlet_Key'] = train_df['Item_Identifier'] + "_" + train_df['Outlet_Identifier']
test_df['Item_Outlet_Key']  = test_df['Item_Identifier'] + "_" + test_df['Outlet_Identifier']
# Check example
train_df[['Item_Identifier', 'Outlet_Identifier', 'Item_Outlet_Key']].head()

print (len(train_df["Item_Outlet_Key"].unique()))

# From now on we will use this key combinatio for item and outlet combination while merging and tracking, however we will pass both of them separately in model

# ### Number of unique values in each categorical columns
print ("Number of unique values in each categorical columns")

print (f'Ambiguous values in Item fat content: {train_df["Item_Fat_Content"].unique()}')

# - There seems to be no problem in using item identifier and outlier idnetifier as features directky in model.
# - There needs to be done a cleaning on item_Fat_Content columns, Low FAt, low fat and LF should be same category. Also, Regular and Reg should be same category
# - All other categorical columns need no further cleaning, however we need to understand if these columns have real impact on sales numbers 

# ### Clean Item_Fat_Content column
print ("Cleaning Item_Fat_Content column")
train_df['Item_Fat_Content'] = train_df['Item_Fat_Content'].replace({'LF': 'Low Fat',
                                                                  'low fat': 'Low Fat',
                                                                  'reg': 'Regular'})

test_df['Item_Fat_Content'] = test_df['Item_Fat_Content'].replace({'LF': 'Low Fat',
                                                             'low fat': 'Low Fat',
                                                             'reg': 'Regular'})

print (f"Cleaned Item_Fat_Content in train: {train_df['Item_Fat_Content'].unique()}")
print (f"Cleaned Item_Fat_Content in test: {test_df['Item_Fat_Content'].unique()}")


# ### Variation and count of records for each categoical feature

# As seen above, all the categorical features alone are not a very good predictors, we might need to feature engineer them further if model does not perform using these features only.
# Also a lot of features have low count with high varaitions, we will need to regularize the linear model

# ### Feature engineering based on findinds above
print ("Adding engineered features")

# #### Early Late outlate
print ("Adding Early/Late outlet")

# As Outlet establishment year seems not to have significant effect as such we can create derived  feature base on Outlet “vintage” effect: Older outlets (opened before 2000) might have loyal customers, more stable sales. Newer outlets (opened after 2000s) might have growth potential or variability.

# Create Early vs Late outlet feature
train_df['Outlet_Era'] = train_df['Outlet_Establishment_Year'].apply(lambda x: 'Early' if x < 2000 else 'Late')
test_df['Outlet_Era'] = test_df['Outlet_Establishment_Year'].apply(lambda x: 'Early' if x < 2000 else 'Late')
# Check distribution
print(train_df['Outlet_Era'].value_counts())

# Group summary
era_summary = train_df.groupby('Outlet_Era')['Item_Outlet_Sales'].agg(mean_sales='mean',std_sales='std').reset_index()

# #### Broad Category of items
print ("Adding Broad Category of items")
# we can add broader categories for item category as varaibility across granularity could not be a key predictor
# Foods, Drinks & Non-Consumable
print (train_df['Item_Type'].unique())
print (test_df['Item_Type'].unique())
item_category_map = {'Dairy': 'Foods', 
                     'Soft Drinks': 'Drinks',
                     'Meat': "Foods",
                     'Fruits and Vegetables': 'Foods',
                     'Household': 'Non-Consumable', 
                     'Baking Goods': 'Foods',                     
                     'Snack Foods': 'Foods',
                     'Frozen Foods': 'Foods',
                     'Breakfast': 'Foods',
                     'Health and Hygiene': 'Non-Consumable',
                     'Hard Drinks': 'Drinks',
                     'Canned': 'Foods',
                     'Breads': 'Foods',
                     'Starchy Foods': 'Foods',
                     'Bakery': 'Foods',
                     'Others': 'Non-Consumable',
                     'Seafood':'Foods'}

train_df['Item_Category'] = train_df['Item_Type'].map(item_category_map)
test_df['Item_Category'] = test_df['Item_Type'].map(item_category_map)


# #### Consumable vs Non-Consumable Flag
print ("Adding Consumable vs Non-Consumable Flag")
train_df['Is_Consumable'] = train_df['Item_Category'].apply(lambda x: 'Yes' if x != 'Non-Consumable' else 'No')
test_df['Is_Consumable'] = test_df['Item_Category'].apply(lambda x: 'Yes' if x != 'Non-Consumable' else 'No')

# Group summaries
cat_summary = train_df.groupby('Item_Category')['Item_Outlet_Sales'].agg(mean_sales='mean', std_sales='std', count='count').reset_index()

consumable_summary = train_df.groupby('Is_Consumable')['Item_Outlet_Sales'].agg(mean_sales='mean', std_sales='std', count='count').reset_index()


# ## Profiling for Numerical columns

# The numerical variables that we have in data  - Item_weight, Item_Visibility, Item_MRP, 

# We need to understand what will be the impact of including these varaible in the model.
numerical_cols = ['Item_Weight', 'Item_Visibility', 'Item_MRP'] # excluding the Item_Outlet_Sales column as target here

# - As seen above,Item weight seems to be close to normal distribution with no major skew
# - However there is a right skew in case of Item_Visibility. We should log transform it to have normal distribution to increase predictability
# - There seems to be binning effect in case of Item_MRP. We can form cluster for each bin here
# - before Transformation and feature engineering here,lets see bi-variate realtion ship of these variables with target - Item_Outlet_Sales

# ### Correlarion - absolute target " Item_Outlet_Sales"
corr_matrix = train_df[numerical_cols + ["Item_Outlet_Sales"]].corr()

# As seen above Item_MRP has decent relationship with our target - Item_Outlet_Sales. Also, Ther is no sign of multicollineariyin data

# ### Correlaton - log transform target "Item_Outlet_Sales"
corr_matrix = train_df[numerical_cols + ["Item_Outlet_Sales_Log"]].corr()

# As seen above Item_MRP has decent relationship with our target - Item_Outlet_Sales_Log as well.

# ## Feature Engineering 

# ### Cluster based on MRP as we seen in distribution above
print ("Adding Cluster based on MRP")
# Very High, HIgh, Medium & Low price clusters
train_df['MRP_Cluster'] = pd.qcut(train_df['Item_MRP'], q=4, 
                               labels=['Low', 'Medium', 'High', 'Very High'])
test_df['MRP_Cluster'] = pd.qcut(test_df['Item_MRP'], q=4, 
                              labels=['Low', 'Medium', 'High', 'Very High'])

# Check cluster distribution
print(f"MRP cluster distribution: {train_df['MRP_Cluster'].value_counts()}")

# ### Mean Sales by Item_Category, Is_Consumable, Item_Type, Outlet_Type, Outlet_Location_Type, Outlet_Era
print ("Adding Mean Sales by Item_Category, Is_Consumable, Item_Type, Outlet_Type, Outlet_Location_Type, Outlet_Era ")
mean_sales_item_category = train_df.groupby('Item_Category')['Item_Outlet_Sales'].mean()
train_df['Mean_Sales_Item_Category'] = train_df['Item_Category'].map(mean_sales_item_category)
test_df['Mean_Sales_Item_Category'] = test_df['Item_Category'].map(mean_sales_item_category)

mean_sales_consumable = train_df.groupby('Is_Consumable')['Item_Outlet_Sales'].mean()
train_df['Mean_Sales_Is_Consumable'] = train_df['Is_Consumable'].map(mean_sales_consumable)
test_df['Mean_Sales_Is_Consumable'] = test_df['Is_Consumable'].map(mean_sales_consumable)

mean_sales_itype = train_df.groupby('Item_Type')['Item_Outlet_Sales'].mean()
train_df['Mean_Sales_Item_Type'] = train_df['Item_Type'].map(mean_sales_itype)
test_df['Mean_Sales_Item_Type'] = test_df['Item_Type'].map(mean_sales_itype)

mean_sales_oltype = train_df.groupby('Outlet_Location_Type')['Item_Outlet_Sales'].mean()
train_df['Mean_Sales_Outlet_Location_Type'] = train_df['Outlet_Location_Type'].map(mean_sales_oltype)
test_df['Mean_Sales_Outlet_Location_Type'] = test_df['Outlet_Location_Type'].map(mean_sales_oltype)

mean_sales_otype = train_df.groupby('Outlet_Type')['Item_Outlet_Sales'].mean()
train_df['Mean_Sales_Outlet_Type'] = train_df['Outlet_Type'].map(mean_sales_otype)
test_df['Mean_Sales_Outlet_Type'] = test_df['Outlet_Type'].map(mean_sales_otype)

mean_sales_eratype = train_df.groupby('Outlet_Era')['Item_Outlet_Sales'].mean()
train_df['Mean_Sales_Outlet_Era'] = train_df['Outlet_Era'].map(mean_sales_eratype)
test_df['Mean_Sales_Outlet_Era'] = test_df['Outlet_Era'].map(mean_sales_eratype)


# ### Price per Unit Weight
print ('Adding  Price per Unit Weight')
train_df['Price_per_Unit_Weight'] = train_df['Item_MRP'] / train_df['Item_Weight']
test_df['Price_per_Unit_Weight'] = test_df['Item_MRP'] / test_df['Item_Weight']


# ### Outlet Age and Visibility per age 
print ("Adding Outlet Age and Visibility per age")
train_df['Outlet_Age'] = 2013 - train_df['Outlet_Establishment_Year'] # 2013 beaing the minimum of outlet stablishment eyar
test_df['Outlet_Age'] = 2013 - test_df['Outlet_Establishment_Year']

# Visibility per Age (Avoid division by 0)
train_df['Visibility_per_Age'] = train_df['Item_Visibility'] / (train_df['Outlet_Age'] + 1)
test_df['Visibility_per_Age'] = test_df['Item_Visibility'] / (test_df['Outlet_Age'] + 1)


# ### Cleaning engineered features
print ("Cleaning engineered features")
# #### Checking missing values
print ("Checking missing values")
print (train_df.isna().sum()/train_df.shape[0])
print (test_df.isna().sum()/test_df.shape[0])

print ("Chceking if inf or -inf exists")
# #### Chceking if inf or -inf exists
# Train data
numeric_df = train_df.select_dtypes(include=[np.number])
print (f'Train data:{np.isinf(numeric_df.to_numpy()).any()}')

# Test data
numeric_df = test_df.select_dtypes(include=[np.number])
print (f'Test data:{np.isinf(numeric_df.to_numpy()).any()}')


# No infinity or missing values in the newly added columns

# ### Correlation for all the numerical features together
numerical_cols = ['Item_Weight', 'Item_Visibility','Item_MRP', 
                  'Mean_Sales_Item_Category', 'Mean_Sales_Is_Consumable',
                  'Mean_Sales_Item_Type', 'Mean_Sales_Outlet_Location_Type',
                  'Mean_Sales_Outlet_Type', 'Mean_Sales_Outlet_Era',
                  'Price_per_Unit_Weight', 'Outlet_Age', 'Visibility_per_Age']

numerical_cols = numerical_cols + ["Item_Outlet_Sales"]
print (numerical_cols)
corr_matrix = train_df[numerical_cols].corr()

numerical_cols = numerical_cols + ["Item_Outlet_Sales_Log"]
print (numerical_cols)
corr_matrix = train_df[numerical_cols].corr()

# There is no sign of multi-collinearity with introduction of these varables. We will try to train both linear an light gbm model with these set of variables

# ## Encoding data for modeling
print ("Encoding data for modeling")
#Note: Mentioned above we will train two models, one linear regeression and other lightgbm. Lightgbm can work with labelled feature however linear regression needs one-hot encoding. Thus, we prepare two sets of traina and test, one for linear and other for lightgbm
# ### Lightgbm data
train_lgbm = train_df[set(train_df.columns).difference(set(["Item_Outlet_Key"]))].copy()
test_lgbm = test_df[set(test_df.columns).difference(set(["Item_Outlet_Key"]))].copy()
print (train_lgbm.shape)
print (test_lgbm.shape)

# Converting dtype of each variable to category (supported by lightgbm) 
categorical_cols = train_df.select_dtypes(include=['object','category']).columns.tolist()

for col in set(categorical_cols).difference(set(["Item_Outlet_Key"])):
    train_lgbm[col] = train_lgbm[col].astype('category')
    test_lgbm[col] = test_lgbm[col].astype('category')

print (train_lgbm.dtypes)


# ### Linear Regression data
train_linear = pd.get_dummies(train_df[set(train_df.columns).difference(set(["Item_Outlet_Key"]))].copy(), columns=list(set(categorical_cols).difference(set(["Item_Outlet_Key"]))), drop_first=True)
test_linear = pd.get_dummies(test_df[set(test_df.columns).difference(set(["Item_Outlet_Key"]))].copy(), columns=list(set(categorical_cols).difference(set(["Item_Outlet_Key"]))), drop_first=True)

# Aligning columns in both train and test
train_linear, test_linear = train_linear.align(test_linear, join='left', axis=1, fill_value=0)


# ## Train and validation split

# ### Linear regression

# We will use log transformed column as our target, as sales in absolute terms is right skewd
target = 'Item_Outlet_Sales_Log'
X_linear = train_linear.drop(columns=['Item_Outlet_Sales', target])
y_linear = train_linear[target]

# 80-20 split
X_train_lin, X_val_lin, y_train_lin, y_val_lin = train_test_split(X_linear, y_linear, test_size=0.2, random_state=42)
print (X_train_lin.shape)
print (X_val_lin.shape)
print (y_train_lin.shape)
print (y_val_lin.shape)


# ### Light GBM
X_lgbm = train_lgbm.drop(columns=['Item_Outlet_Sales', target])
y_lgbm = train_lgbm[target]

X_train_lgb, X_val_lgb, y_train_lgb, y_val_lgb = train_test_split(X_lgbm, y_lgbm, test_size=0.2, random_state=42)
print (X_train_lgb.shape)
print (X_val_lgb.shape)
print (y_train_lgb.shape)
print (y_val_lgb.shape)


# ## Modeling

# - Three step approach:
#     1. baseline linear regression
#     2. baseline Lght GBM 
#     3. Hyper parameter tuned Light GBM

# ### Base Line Linear Regression
print ("Building base Line Linear Regression")
# #### Fitting model
lin_reg = LinearRegression()
lin_reg.fit(X_train_lin, y_train_lin,)

# #### Performance on validation datset
y_pred_lin_log = lin_reg.predict(X_val_lin)

# Convert predictions back from log scale
y_pred_lin = np.expm1(y_pred_lin_log)
y_val_lin_actual = np.expm1(y_val_lin)

print (np.quantile(y_pred_lin,0.25))
print (np.quantile(y_pred_lin,0.50))
print (np.quantile(y_pred_lin,0.90))
print (np.quantile(y_pred_lin,0.99))
print (y_pred_lin.max())

# Checking number of inf predictions
print (np.isinf(y_pred_lin).sum())

# Convert predictions back from log scale (treating large predictions)
y_pred_lin_log_clipped = np.clip(y_pred_lin_log, a_min=-5, a_max=15)
y_pred_lin = np.expm1(y_pred_lin_log_clipped)

# Chceking if conversion worked 
print (np.isinf(y_pred_lin).sum())

# Calculate RMSE
rmse_lin = np.sqrt(mean_squared_error(y_val_lin_actual, y_pred_lin))
print(f"Base Linear Regression RMSE: {rmse_lin:.4f}")

# #### Elastic net regresion base line
print ("Building Elastic net regresion base line")
# The model has an RMSE of 137067, which is pretty high and expected. We will tune base line linear regression to remove any effect of multilcollinearity and stop overfitting in case. We will use elastic net regression combining Ridge (L2) and Lasso (L1)

elastic_net = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42)
elastic_net.fit(X_train_lin, y_train_lin)
y_pred_en_log = elastic_net.predict(X_val_lin)
y_pred_en_log_clipped = np.clip(y_pred_en_log, a_min=-5, a_max=15)
y_pred_en = np.expm1(y_pred_en_log_clipped)# Convert back to original scale
y_val_en_actual = np.expm1(y_val_lin)

# RMSE on validation
rmse_en = np.sqrt(mean_squared_error(y_val_en_actual, y_pred_en))
print(f"ElasticNet RMSE: {rmse_en:.2f}")

# We have achived a pretty decent RMSE with regularization of RMSE = 1155. Let's keep this as our baseline model to comare against Light GBM

# ### Baseline Light GBM model
print ("Building Baseline Light GBM model")
# #### Creating dataset for light gbm
categorical_cols_lgbm = [col for col in X_train_lgb.columns if X_train_lgb[col].dtype.name == 'category']
train_data = lgb.Dataset(X_train_lgb, label=y_train_lgb, categorical_feature=categorical_cols_lgbm)
val_data = lgb.Dataset(X_val_lgb, label=y_val_lgb, categorical_feature=categorical_cols_lgbm)


# #### Fitting model
# Baseline parameters
params = {'objective': 'regression',
          'metric': 'rmse',
          'boosting_type': 'gbdt',
          'learning_rate': 0.05,
          'num_leaves': 31,
          'verbose': -1}


# Train model
lgbm_model = lgb.train(params,
                       train_data,
                       valid_sets=[train_data, val_data],
                       num_boost_round=500,
                       early_stopping_rounds=50,
                       verbose_eval=50)


# #### Performance on validation dataset
y_pred_lgbm_log = lgbm_model.predict(X_val_lgb, num_iteration=lgbm_model.best_iteration)
# Convert back to original scale
y_pred_lgbm = np.expm1(y_pred_lgbm_log)
y_val_actual = np.expm1(y_val_lgb)
# RMSE
rmse_lgbm = np.sqrt(mean_squared_error(y_val_actual, y_pred_lgbm))
print(f"LightGBM Baseline RMSE: {rmse_lgbm:.2f}")

# We achived an RMSE of 1050 with baseline Light GBM model. This is an improvement. As last step in our modeling we will do  a bayesina search for hyperparameter tuning to arrive at the best model

# ### Tuned Light GBM model
print ("Bayesian Optimization for LightGBM")
# #### Bayesian Optimization for LightGBM
def baysian_search(trial):
    param_grid = {'objective': 'regression',
                  'metric': 'rmse',
                  'boosting_type': 'gbdt',
                  'verbosity': -1,
                  'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                  'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                  'max_depth': trial.suggest_int('max_depth', 3, 12),
                  'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 10, 100),
                  'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
                  'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 1.0),
                  'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
                  'lambda_l1': trial.suggest_float('lambda_l1', 0.0, 5.0),
                  'lambda_l2': trial.suggest_float('lambda_l2', 0.0, 5.0)}
    
    train_data = lgb.Dataset(X_train_lgb, label=y_train_lgb)
    val_data = lgb.Dataset(X_val_lgb, label=y_val_lgb)
    
    # Train model
    model = lgb.train(
        param_grid,
        train_data,
        valid_sets=[val_data],
        num_boost_round=1000,
        early_stopping_rounds=50,
        verbose_eval=False)
    
    # Predict on validation set
    preds_log = model.predict(X_val_lgb, num_iteration=model.best_iteration)
    preds = np.expm1(preds_log)
    y_val_actual = np.expm1(y_val_lgb)
    
    rmse = np.sqrt(mean_squared_error(y_val_actual, preds))
    return rmse

# optimization
optuna.logging.set_verbosity(optuna.logging.WARNING)
optimization = optuna.create_study(direction='minimize')
optimization.optimize(baysian_search, n_trials=50)

print("Best RMSE:", optimization.best_value)
print("Best Params:", optimization.best_params)

# Note: We will use the best params to train the model now.


# #### Final light GBM model
best_params = optimization.best_params
best_params.update({
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'verbosity': -1
})

print (best_params)
light_gbm_final = lgb.train(best_params,
                            lgb.Dataset(X_train_lgb, label=y_train_lgb),
                            valid_sets=[lgb.Dataset(X_val_lgb, label=y_val_lgb)],
                            num_boost_round=1000,
                            early_stopping_rounds=50,
                            verbose_eval=50)


# #### Performace on validation dateset
final_preds_log = light_gbm_final.predict(X_val_lgb, num_iteration=light_gbm_final.best_iteration)
final_preds = np.expm1(final_preds_log)
rmse_final = np.sqrt(mean_squared_error(np.expm1(y_val_lgb), final_preds))
print(f"Final LightGBM RMSE after tuning: {rmse_final:.2f}")

# # Final Model
print ("Building Final submission model & generating prediction file")
# We will use Light GBM tuned model as our final model , train on full training dataseta and use it to prdict on test

full_data = lgb.Dataset(train_lgbm.drop(columns=['Item_Outlet_Sales', target]), label=train_lgbm["Item_Outlet_Sales_Log"])


best_params = optimization.best_params
best_params.update({
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'verbosity': -1
})

# Train final model
submission_model = lgb.train(best_params,
                             full_data,
                             num_boost_round=optimization.best_trial.user_attrs.get("best_iteration", 1000))


# # Sales prediction for submission
y_test_pred_log = submission_model.predict(test_lgbm, 
                                    num_iteration=submission_model.best_iteration)

# Convert back to original scale
y_test_pred = np.expm1(y_test_pred_log)
# Adding predictions to test dataframe
test_lgbm['Item_Outlet_Sales'] = y_test_pred
submit_df = test_lgbm[['Item_Identifier','Outlet_Identifier','Item_Outlet_Sales']]
submit_df.to_csv("Submission_predictions.csv",index=False)