# ======================================================
# 06_sensitivity_analysis.R
# Purpose: Sensitivity analysis in monitored cohorts
# ======================================================
library(dplyr)
library(pROC)
library(lightgbm)

out_dir <- "output"
# 需加载术后肌酐监测数据（假设已包含在原始表格中）
valid <- read.csv(file.path(out_dir, "SDPH_valid_imputed.csv"))
inspire <- read.csv(file.path(out_dir, "INSPIRE_imputed.csv"))

# 假设数据中有列 post_cr_measured (1=测了, 0=未测)
sens_valid <- valid %>% filter(post_cr_measured == 1)
sens_inspire <- inspire %>% filter(post_cr_measured == 1)

features <- c("age", "alb_cr_ratio", "sex_female", "glucose")
lgb_model <- readRDS(file.path(out_dir, "lightgbm_final.rds"))

# Predict
p_va <- predict(lgb_model, as.matrix(sens_valid[, features]))
p_in <- predict(lgb_model, as.matrix(sens_inspire[, features]))

cat("Sensitivity Analysis AUC (SDPH):", auc(roc(sens_valid$aki, p_va)), "\n")
cat("Sensitivity Analysis AUC (INSPIRE):", auc(roc(sens_inspire$aki, p_in)), "\n")

# 重新拟合多因素 Logistic 计算 OR 值
# ...
cat("06 Done.\n")
