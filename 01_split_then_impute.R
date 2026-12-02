# ======================================================
# 01_split_then_impute.R
# Purpose: Stratified 70:30 split, missForest imputation (no leakage)
# ======================================================
library(readxl)
library(dplyr)
library(missForest)
library(caret)

# --- Configuration ---
path_sdph_raw    <- "data/SDPH_raw.xlsx" 
path_inspire_raw <- "data/INSPIRE_raw.xlsx"
out_dir          <- "output"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# --- Helper: clean vector ---
clean_vec <- function(x) {
  x <- as.numeric(x)
  x[is.infinite(x)] <- NA; x[is.nan(x)] <- NA
  if(all(is.na(x))) return(rep(0, length(x)))
  med <- median(x, na.rm = TRUE)
  x[is.na(x)] <- med
  return(x)
}

# --- Load Data ---
cat("Loading raw data...\n")
sdph_raw <- read_excel(path_sdph_raw)
inspire_raw <- read_csv(path_inspire_raw)

# --- Process SDPH ---
sdph_clean <- sdph_raw %>%
  mutate(
    age = clean_vec(年龄),
    sex_female = as.integer(grepl("女|Female", 性别)),
    pre_alb = clean_vec(`术前last白蛋白`) / 10,
    pre_cr = clean_vec(`术前last肌酐`) / 88.4,
    alb_cr_ratio = pre_alb / pre_cr,
    glucose = clean_vec(`术前last葡萄糖`),
    aki = as.integer(clean_vec(aki))
  ) %>% filter(!is.na(aki), is.finite(alb_cr_ratio), alb_cr_ratio > 0)

features_final <- c("age", "alb_cr_ratio", "sex_female", "glucose")
sdph_full <- sdph_clean %>% select(all_of(features_final), aki)

# --- Stratified Split (70:30) ---
set.seed(42)
train_idx <- createDataPartition(sdph_full$aki, p = 0.7, list = FALSE)
train_raw <- sdph_full[train_idx, ]
valid_raw <- sdph_full[-train_idx, ]

cat("Train n =", nrow(train_raw), "| Valid n =", nrow(valid_raw), "\n")

# --- MissForest Imputation ---
cat("Running missForest...\n")
set.seed(42)
mf_fit <- missForest(train_raw %>% select(-aki), maxiter = 10, ntree = 100)

train_imp <- bind_cols(train_raw %>% select(aki), mf_fit$ximp)
valid_imp <- bind_cols(valid_raw %>% select(aki), 
                       missForest(train_raw %>% select(-aki), xtest = valid_raw %>% select(-aki), maxiter = 10, ntree = 100)$ximp)

# --- Save outputs ---
write.csv(train_imp, file.path(out_dir, "SDPH_train_imputed.csv"), row.names = FALSE)
write.csv(valid_imp, file.path(out_dir, "SDPH_valid_imputed.csv"), row.names = FALSE)
saveRDS(mf_fit, file.path(out_dir, "missForest_imputer.rds"))
cat("01 Done.\n")
