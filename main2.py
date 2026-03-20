from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import io
import base64
import matplotlib.pyplot as plt
from randomforestregr import RandomForest  # Ваша модель
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor as SklearnRF
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.metrics import mean_squared_error

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    results = None
    if request.method == 'POST':
        # 1. Отримання параметрів
        n_trees = int(request.form.get('n_trees', 50))
        depth = int(request.form.get('depth', 15))
        
        # 2. Підготовка даних
        df = pd.read_csv('bmw_global_sales_2018_2025.csv')
        # Видаляємо цільову змінну та перетворюємо категорії в dummy
        X = pd.get_dummies(df.drop(columns=['Units_Sold'])).to_numpy(dtype=np.float64)
        y = df['Units_Sold'].to_numpy(dtype=np.float64)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 3. Навчання ВЛАСНОЇ моделі
        custom_model = RandomForest(n_estimators=n_trees, max_depth=depth, max_features='sqrt')
        custom_model.fit(X_train, y_train)
        y_pred_custom = custom_model.predict(X_test)
        rmse_custom = np.sqrt(mean_squared_error(y_test, y_pred_custom))

        # 4. Навчання моделі SKLEARN
        sk_model = SklearnRF(n_estimators=n_trees, max_depth=depth, max_features='sqrt', random_state=42)
        sk_model.fit(X_train, y_train)
        y_pred_sk = sk_model.predict(X_test)
        rmse_sk = np.sqrt(mean_squared_error(y_test, y_pred_sk))
        
        # 5. Створення графіка порівняння
        plt.figure(figsize=(8, 5))
        plt.scatter(y_test, y_pred_custom, alpha=0.6, label=f'Custom (RMSE: {rmse_custom:.2f})', color='blue')
        plt.scatter(y_test, y_pred_sk, alpha=0.2, label=f'Sklearn (RMSE: {rmse_sk:.2f})', color='red', )
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2, label='Ideal')
        
        plt.xlabel('Actual Sales')
        plt.ylabel('Predicted Sales')
        plt.title('Comparison: Custom vs Sklearn')
        plt.legend()
        
        # Конвертація графіка в base64
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close() # Важливо закривати графік для економії пам'яті
        
        results = {
            "r2": round(r2_score(y_test,y_pred_custom)),
            'mae_custom': round(mean_absolute_error(y_test, y_pred_custom), 2),
            'rmse_custom': round(rmse_custom, 2),
            'rmse_sk': round(rmse_sk, 2),
            'plot': plot_url
        }

    return render_template('index.html', results=results)

if __name__ == '__main__':
    app.run(debug=True)