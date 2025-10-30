# ## 1. Setup and Library Imports
print("--- 1. Loading Libraries ---")
import pandas as pd
import numpy as np
import os
import re
import warnings
from tqdm import tqdm
import gc

# Text Processing
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import nltk

# Image Processing
import torch
import timm
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast

# Machine Learning
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

# --- Function and Class Definitions ---
def preprocess_text(text):
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    if pd.isna(text): return ""
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words]
    return ' '.join(words)

def extract_text_features(df):
    df_new = df.copy()
    # Keep original text for stats before lowercasing
    original_text_col = df_new['catalog_content'].fillna('')
    text_col = original_text_col.str.lower()
    
    # UPGRADE: Add new text statistics as features
    df_new['text_len'] = original_text_col.str.len()
    df_new['word_count'] = original_text_col.str.split().str.len().fillna(0)

    df_new['quantity'] = text_col.str.extract(r'(\d+)\s*(?:pack|count|ct)', re.IGNORECASE).astype(float).fillna(1)
    weight_oz = text_col.str.extract(r'(\d+\.?\d*)\s*(?:oz|ounce)', re.IGNORECASE).astype(float).fillna(0)
    weight_lb = text_col.str.extract(r'(\d+\.?\d*)\s*(?:lb|pound)', re.IGNORECASE).astype(float).fillna(0)
    df_new['total_weight_oz'] = weight_oz + (weight_lb * 16)
    df_new['total_weight_oz'] = df_new['total_weight_oz'].replace(0, 1).fillna(1)
    keywords = ['organic', 'gluten-free', 'sugar-free', 'kosher', 'non-gmo', 'vegan']
    for keyword in keywords:
        df_new[f'is_{keyword.replace("-", "_")}'] = text_col.str.contains(keyword, regex=True).astype(int)
    return df_new

class ImageFileDataset(Dataset):
    def __init__(self, file_paths, transform):
        self.file_paths = file_paths
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        try:
            img = Image.open(file_path).convert("RGB")
            return self.transform(img)
        except Exception:
            # EfficientNet-B3 expects a 304x304 image, so return a zero tensor of that size on failure
            return torch.zeros((3, 304, 304))

def smape(y_true, y_pred):
    num = np.abs(y_pred - y_true)
    den = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(np.where(den == 0, 0, num / den)) * 100

# --- MAIN EXECUTION SCRIPT ---
def main():
    # --- Basic Setup ---
    warnings.filterwarnings('ignore')
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')
    print("Libraries loaded successfully!\n")

    # ## 2. Load Data
    print("--- 2. Loading Data ---")
    DATA_DIR = '/kaggle/input/amazon-ml-challenge-2025'
    IMAGE_DATA_DIR = '/kaggle/input/amazon-challenge-images/images'

    try:
        train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
        test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
        print("Datasets loaded successfully!")
    except FileNotFoundError:
        print(f"Error: Dataset files not found in '{DATA_DIR}'. Please check the path.")
        exit()

    y = train_df['price']
    train_ids = train_df['sample_id']
    test_ids = test_df['sample_id']
    combined_df = pd.concat([train_df.drop('price', axis=1), test_df], ignore_index=True)
    print(f"Total rows to process: {len(combined_df)}\n")

    # ## 3. Feature Engineering
    print("--- 3. Starting Feature Engineering ---")

    # ### 3.1 Text Features
    print("Step 3.1: Processing text features...")
    tqdm.pandas(desc="Cleaning Text")
    combined_df['cleaned_catalog_content'] = combined_df['catalog_content'].progress_apply(preprocess_text)
    combined_df = extract_text_features(combined_df)

    # UPGRADE: Increased feature dimensions
    tfidf_vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
    tfidf_features = tfidf_vectorizer.fit_transform(combined_df['cleaned_catalog_content'])
    svd = TruncatedSVD(n_components=120, random_state=42)
    tfidf_svd_features = svd.fit_transform(tfidf_features)
    text_features_df = pd.DataFrame(tfidf_svd_features, columns=[f'tfidf_svd_{i}' for i in range(120)])
    print("Text features created successfully.")

    # ### 3.2 Image Features (Reading from Kaggle Dataset)
    print("\nStep 3.2: Processing image features from pre-uploaded Kaggle dataset...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # UPGRADE: Switched to a more powerful image model, EfficientNet-B3
    image_model = timm.create_model('efficientnet_b3', pretrained=True, num_classes=0).to(device)
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs!")
        image_model = torch.nn.DataParallel(image_model)
    image_model.eval()

    # Get the correct input size for the new model
    model_input_size = image_model.module.default_cfg['input_size'][1] # [channels, height, width]
    
    transform = transforms.Compose([
        transforms.Resize(model_input_size + 32),
        transforms.CenterCrop(model_input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    local_image_paths = [os.path.join(IMAGE_DATA_DIR, f"{sid}.jpg") for sid in combined_df['sample_id']]
    image_dataset = ImageFileDataset(local_image_paths, transform)
    image_loader = DataLoader(image_dataset, batch_size=128, shuffle=False, num_workers=4) # Reduced batch size for larger model

    all_embeddings = []
    for images in tqdm(image_loader, desc="Generating Image Embeddings"):
        images = images.to(device)
        with torch.no_grad():
            with autocast(enabled=(device=='cuda')):
                embeddings = image_model(images)
                all_embeddings.append(embeddings.cpu().numpy())
    
    final_image_embeddings = np.vstack(all_embeddings)
    image_features_df = pd.DataFrame(final_image_embeddings, index=combined_df.index).add_prefix('img_embed_')
    print("\nImage features created successfully.")
    
    del final_image_embeddings, all_embeddings, image_model
    gc.collect()
    torch.cuda.empty_cache()

    # ### 3.3 Combine All Features
    print("\nStep 3.3: Combining all features...")
    advanced_text_cols = [
        'quantity', 'total_weight_oz', 'text_len', 'word_count',
        'is_organic', 'is_gluten_free', 'is_sugar_free', 'is_kosher', 'is_non_gmo', 'is_vegan'
    ]
    final_features_df = pd.concat([text_features_df, combined_df[advanced_text_cols], image_features_df], axis=1)
    
    del text_features_df, image_features_df, combined_df, tfidf_features, tfidf_svd_features
    gc.collect()

    X = final_features_df
    X_train = X.iloc[:len(train_df)]
    X_test = X.iloc[len(train_df):]
    
    del final_features_df
    gc.collect()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    del X_train, X_test
    gc.collect()

    print(f"Data is ready for training. Final feature count: {X_train_scaled.shape[1]}\n")

    # ## 4. Model Evaluation & Training
    print("--- 4. Evaluating Model Performance with Cross-Validation ---")
    
    # UPGRADE: Tuned hyperparameters for LightGBM
    lgbm_params = {
        'objective': 'regression_l1',
        'metric': 'mae',
        'n_estimators': 10000,
        'learning_rate': 0.02,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'lambda_l1': 0.1,
        'lambda_l2': 0.1,
        'num_leaves': 31,
        'verbose': -1,
        'n_jobs': -1,
        'seed': 42,
        'boosting_type': 'gbdt',
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    smape_scores = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_scaled, y)):
        print(f"--- Training Fold {fold+1}/5 ---")
        X_train_cv, X_val_cv = X_train_scaled[train_idx], X_train_scaled[val_idx]
        y_train_cv, y_val_cv = y.iloc[train_idx], y.iloc[val_idx]

        model = lgb.LGBMRegressor(**lgbm_params)
        model.fit(X_train_cv, y_train_cv, eval_set=[(X_val_cv, y_val_cv)],
                  callbacks=[lgb.early_stopping(200, verbose=False)])

        val_preds = model.predict(X_val_cv)
        val_preds[val_preds < 0] = 0
        score = smape(y_val_cv, val_preds)
        smape_scores.append(score)
        print(f"SMAPE for Fold {fold+1}: {score:.4f}%")

    print(f"\n--- Cross-Validation Results ---\nAverage SMAPE Score: {np.mean(smape_scores):.4f}%\n")

    # ## 5. Final Prediction
    print("--- 5. Training Final Model and Creating Submission File ---")
    final_model = lgb.LGBMRegressor(**lgbm_params)
    final_model.fit(X_train_scaled, y)
    predictions = final_model.predict(X_test_scaled)
    predictions[predictions < 0] = 0
    
    del final_model, X_train_scaled, X_test_scaled, y
    gc.collect()

    submission_df = pd.DataFrame({'sample_id': test_ids, 'price': predictions})
    submission_file_path = 'submission.csv'
    submission_df.to_csv(submission_file_path, index=False)
    print(f"✅ Submission file created successfully at: {submission_file_path}")
    print("Preview of your submission file:")
    print(submission_df.head())

    # ## 6. Final Performance Report
    if 'smape_scores' in locals() and len(smape_scores) > 0:
        average_smape = np.mean(smape_scores)
        print("\n--- Model Performance Summary ---")
        print(f"✅ Average SMAPE Score (from {len(smape_scores)}-fold CV): {average_smape:.4f}%")
    else:
        print("\nCould not find 'smape_scores'.")


if __name__ == '__main__':
    main()