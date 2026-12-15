# CyberSecure Analytics Ltd: privacy-aware phishing detection (COM624 AE1)

Dataset: CEAS_08.csv (Kaggle "Phishing Email Dataset"), 39,154 e-mails.

## Run order
1. `Data Cleaning.ipynb`    reads CEAS_08.csv, cleans and anonymises it, writes `cleaned_ceas08.csv`
2. `Data Features.ipynb`    feature engineering and EDA, writes `features_ceas08.csv` and figures 1-4
3. `Data Clustering.ipynb`  K-Means, DBSCAN, PCA, t-SNE (figures 5-7)
4. `Data Models.ipynb`     Random Forest, Logistic Regression, evaluation, ROC curves, saves `phishing_model.joblib`,
                            `scored_test.csv`, `model_results.csv`
5. `COM624_Colab_LSTM_BERT.ipynb` (Google Colab, GPU) trains LSTM and BERT, returns `colab_results.csv`,
                            `lstm_prob.npy`, `bert_prob.npy`
6. `Data Privacy.ipynb`    federated learning with differential privacy, Laplace noise, writes `privacy_results.csv`
7. `streamlit_app.py`      dashboard: `streamlit run streamlit_app.py` or Start `GUI Start.ipynb` 

## Notes
- All models use the same 80/20 stratified split (random_state = 42).
- Personal data (sender, receiver, e-mail addresses, links, phone numbers) is removed or masked before modelling.
