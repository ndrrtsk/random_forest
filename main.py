from randomforestregr import RandomForest
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import time
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle

DATASET_NAME = {
    1:"BMW",
    2:"Student Performance",
    3:"California Houses"
}

print("Hi it's my implementation of Random Forest algorithm")
# a = int(input("Please choose what dataset you want:\n 1 - BMW global sales, 2 - Student performance, 3 - California houses: "))
# b = int(input("Please choose number of bootstrap samples(20-100): "))
# c = int(input("Please choose number of trees (3-30): "))
try:
    a = int(input("Please choose what dataset you want:\n 1 - BMW global sales, 2 - Student performance, 3 - California houses: "))
    b = int(input("Please choose number of trees(20-100): "))
    c = int(input("Please choose depth of trees (3-30): "))
    if not (1 <= a <= 3):
        print("Dataset musí byť 1-3")
        exit()

    if not (20 <= b <= 100):
        print("Bootstrap musí byť 20-100")
        exit()

    if not (3 <= c <= 30):
        print("Počet stromov musí byť 3-30")
        exit()
except ValueError:
    print("Введіть числа!")
    exit()



start_time = time.perf_counter()

match a:
    case 1:
        df = pd.read_csv('bmw_global_sales_2018_2025.csv')
        df.head()
        df.info()

        print(df.columns)
        target = 'Units_Sold'
        X = df.drop(columns=[target])
        y = df[target]
        X = pd.get_dummies(X)

        X = X.to_numpy(dtype=np.float64)
        y = y.to_numpy(dtype=np.float64)
    case 2:
        df = pd.read_csv("Student_Performance.csv")
        df.head()
        df.info()
        df['Extracurricular Activities'] = df['Extracurricular Activities'].map({'Yes': 1, 'No': 0})
        target = "Performance Index"
        features = [col for col in df.columns if col!= target]
        X = df[features].to_numpy(dtype=np.float64)
        y = df[target].to_numpy(dtype=np.float64)
        # print(df.columns)
    case 3:
        df = pd.read_csv("housing.csv")
        print(df.head())
        print(df.info())

        # цільова змінна
        target = 'median_house_value'
        
        df = pd.get_dummies(df, columns=['ocean_proximity'], dtype=int)
        
        df = df.dropna()
        
        X = df.drop(columns=[target]).to_numpy(dtype=np.float64)
        y = df[target].to_numpy(dtype=np.float64)
        
X_train, X_test, y_train, y_test = train_test_split(

    X, y, test_size=0.2, random_state=42
)


model = RandomForest(
    n_estimators=b,
    max_depth=c,
    max_features='sqrt',
    random_state=42
)

model.fit(X_train, y_train)
# pickle_filename = f"{DATASET_NAME[a]}.pkl"
# with open(pickle_filename,'wb') as file:
#     pickle.dump(model, file)




y_pred = model.predict(X_test)



from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("Custom MSE:", mse)
print("Custom RMSE:", rmse)


from sklearn.ensemble import RandomForestRegressor

sk_model = RandomForestRegressor(
    n_estimators=b,
    max_depth=c,
    max_features='sqrt',
    random_state=42
)

sk_model.fit(X_train, y_train)
sk_pred = sk_model.predict(X_test)

# print(f"OOB RMSE (validacia v case ucenia): {model.oob_score_:.2f}")

# print("SKLEARN RMSE:", np.sqrt(mean_squared_error(y_test, sk_pred)))


mse_custom = mean_squared_error(y_test, y_pred)
rmse_custom = np.sqrt(mse_custom)
mae_custom = mean_absolute_error(y_test, y_pred)
r2_custom = r2_score(y_test, y_pred)


rmse_sk = np.sqrt(mean_squared_error(y_test, sk_pred))
r2_sk = r2_score(y_test, sk_pred)
mae_sk = mean_absolute_error(y_test, sk_pred)


print(f"Custom RF  | RMSE: {rmse_custom:.2f} | R2: {r2_custom:.4f} | MAE: {mae_custom:.2f}")
print(f"Sklearn RF | RMSE: {rmse_sk:.2f} | R2: {r2_sk:.4f} | MAE: {mae_sk:.2f}")
end_time = time.perf_counter()
print(f"Cas splnenia ulohy {end_time-start_time:.2f} sekundy")


# Графік 1: Прогноз vs Реальність
match a:
    case 1:
        plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1)
        plt.scatter(y_test, y_pred, alpha=0.5, color='blue', label='Custom RF')
        plt.scatter(y_test, sk_pred, alpha=0.3, color='red', label='Sklearn RF')
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
        plt.xlabel('Actual sales')
        plt.ylabel('Predikcia')
        plt.title('Actual vs Predicted')
        #2 graph
        plt.legend()
        plt.subplot(1, 3, 2)
        residuals = y_test - y_pred
        sns.histplot(residuals, kde=True, color='green')
        plt.title(' (Errors)')
        plt.xlabel('(Units)')
        #3 graph
        plt.subplot(1, 3, 3)
        models = ['Custom RF', 'Sklearn RF']
        rmse_values = [rmse_custom, rmse_sk]
        plt.bar(models, rmse_values, color=['blue', 'red'])
        plt.ylabel('RMSE')
        plt.title('Porovnavanie presnosti modelov')

        plt.tight_layout()
        plt.savefig(f"learn_result/dat{a}trs{b}depth{c}.png")
        plt.show()

    case 2:
        plt.figure(figsize=(5,5))
        plt.scatter(y_test, y_pred, alpha = 0.5, s = 40, color = 'blue', label = "Predikcia modelu")
        plt.scatter(y_test, sk_pred, alpha = 0.5, s = 40, color = 'red', label = "Predikcia sklearn modelu")
        
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2, label='A prefect match')

        plt.xlabel('Performance Index')
        plt.ylabel('Predikovany Performance Index')
        plt.title('Realne a Predikovane hodnoty(Random Forest)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(f"learn_result/dat{a}trs{b}depth{c}.png")
        plt.show()
    case 3:
        plt.figure(figsize=(7, 7))
        plt.scatter(y_test, y_pred, alpha=0.5, s=40, color='blue', label="Custom RF")
        plt.scatter(y_test, sk_pred, alpha=0.5, s=30, color='red', label="Sklearn RF")
        
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='Ідеальна відповідність')
        
        plt.xlabel('Skutočná mediánová cena domu ($)')
        plt.ylabel('Predpokladaná mediánová cena domu ($)')
        plt.title('Skutočné hodnoty vs. predpokladané hodnoty (California Housing)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # зберігаємо графік з параметрами
        plt.savefig(f"learn_result/dat{a}trs{b}depth{c}.png", dpi=150, bbox_inches='tight')
        plt.show()