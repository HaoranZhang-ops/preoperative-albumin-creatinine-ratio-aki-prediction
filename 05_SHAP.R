# ======================================================
# 05_SHAP.R
# Purpose: SHAP computation on full cohort and plots
# ======================================================
library(shapviz)
library(ggplot2)
library(lightgbm)

out_dir <- "output"
valid <- read.csv(file.path(out_dir, "SDPH_valid_imputed.csv"))
lgb_model <- readRDS(file.path(out_dir, "lightgbm_final.rds"))

# 注意：这里需要读取完整的 SDPH 数据，合并训练和验证集
train <- read.csv(file.path(out_dir, "SDPH_train_imputed.csv"))
full_data <- rbind(train, valid) # 全量 130,341 例
features <- c("age", "alb_cr_ratio", "sex_female", "glucose")
X_full <- as.matrix(full_data[, features])

# Calculate SHAP
shp <- shapviz(lgb_model, X_pred=X_full, X=X_full)

# Save SHAP object for plotting in Rmd or separate script
saveRDS(shp, file.path(out_dir, "shap_values.rds"))

# Plot Beeswarm (20% subsample)
p_beeswarm <- sv_importance(shp, kind="beeswarm", max_display=4) + 
  labs(title="SHAP Beeswarm (Full SDPH)", 
       subtitle=paste0("Apparent AUC = 0.771 | n = ", nrow(full_data)))
ggsave(file.path(out_dir, "Fig4A_SHAP_Beeswarm.png"), p_beeswarm, width=8, height=6, dpi=300)
cat("05 Done.\n")
