# ======================================================
# 03_model_training_LightGBM.R
# Purpose: Model comparison, Nested CV, Optimism correction
# ======================================================
library(lightgbm)
library(xgboost)
library(randomForest)
library(glmnet)
library(pROC)
library(caret)

out_dir <- "output"
train <- read.csv(file.path(out_dir, "SDPH_train_imputed.csv"))
valid <- read.csv(file.path(out_dir, "SDPH_valid_imputed.csv"))

features <- c("age", "alb_cr_ratio", "sex_female", "glucose")
X_tr <- as.matrix(train[, features]); y_tr <- train$aki
X_va <- as.matrix(valid[, features]); y_va <- valid$aki

# 1. Train LightGBM
params <- list(objective="binary", num_leaves=8, max_depth=3, learning_rate=0.03)
lgb_model <- lgb.train(params, lgb.Dataset(X_tr, label=y_tr), nrounds=200)

# 2. Nested CV (5x5)
set.seed(42)
outer_folds <- createFolds(y_tr, k=5)
nested_auc <- c()
for(k in 1:5) {
  tr_idx <- unlist(outer_folds[-k]); te_idx <- outer_folds[[k]]
  m <- lgb.train(params, lgb.Dataset(X_tr[tr_idx,], label=y_tr[tr_idx]), nrounds=200)
  p <- predict(m, X_tr[te_idx,])
  nested_auc <- c(nested_auc, auc(roc(y_tr[te_idx], p)))
}

# 3. Bootstrap Optimism (200)
set.seed(42)
optimism <- c()
for(b in 1:200) {
  idx <- sample(1:nrow(X_tr), replace=TRUE)
  m <- lgb.train(params, lgb.Dataset(X_tr[idx,], label=y_tr[idx]), nrounds=200)
  auc_boot <- auc(roc(y_tr[idx], predict(m, X_tr[idx,])))
  auc_oob  <- auc(roc(y_tr[-idx], predict(m, X_tr[-idx,])))
  optimism <- c(optimism, auc_boot - auc_oob)
}

cat("Nested CV AUC:", mean(nested_auc), "\n")
cat("Optimism-corrected AUC:", auc(roc(y_tr, predict(lgb_model, X_tr))) - mean(optimism), "\n")

saveRDS(lgb_model, file.path(out_dir, "lightgbm_final.rds"))
