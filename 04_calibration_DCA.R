# ======================================================
# 04_calibration_DCA.R
# Purpose: Calibration intercept/slope, BSS, Recalibration, DCA
# ======================================================
library(pROC)
library(dplyr)
library(ggplot2)

out_dir <- "output"
valid <- read.csv(file.path(out_dir, "SDPH_valid_imputed.csv"))
inspire <- read.csv(file.path(out_dir, "INSPIRE_imputed.csv"))
lgb_model <- readRDS(file.path(out_dir, "lightgbm_final.rds"))

features <- c("age", "alb_cr_ratio", "sex_female", "glucose")
p_va <- predict(lgb_model, as.matrix(valid[, features]))
p_in <- predict(lgb_model, as.matrix(inspire[, features]))

# Helper for metrics
get_metrics <- function(y, p) {
  lp <- qlogis(pmax(pmin(p, 0.999), 0.001))
  slope <- coef(glm(y ~ lp, family=binomial))[2]
  intercept <- coef(glm(y ~ offset(lp), family=binomial))[1]
  bss <- 1 - mean((p-y)^2) / (mean(y)*(1-mean(y)))
  return(c(Slope=slope, Intercept=intercept, BSS=bss))
}

# Internal
m_va <- get_metrics(valid$aki, p_va)
cat("Internal Metrics:", m_va, "\n")

# External Recalibration (K=5)
set.seed(42)
K <- 5
folds <- cut(seq(1, length(inspire$aki)), breaks=K, labels=FALSE)
p_in_recal <- numeric(length(inspire$aki))
for(k in 1:K) {
  tr <- which(folds != k); te <- which(folds == k)
  lp_tr <- qlogis(pmax(pmin(p_in[tr], 0.999), 0.001))
  m <- glm(inspire$aki[tr] ~ lp_tr, family=binomial)
  lp_te <- qlogis(pmax(pmin(p_in[te], 0.999), 0.001))
  p_in_recal[te] <- plogis(coef(m)[1] + coef(m)[2]*lp_te)
}

m_in <- get_metrics(inspire$aki, p_in_recal)
cat("External Recalibrated Metrics:", m_in, "\n")

# DCA Plotting (simplified)
# ... 此处可添加 DCA 的 ggplot 代码
cat("04 Done.\n")
