# ======================================================
# 07_adjusted_and_RCS_analysis.R
# Purpose: Adjusted OR (per unit/SD) and RCS curve
# ======================================================
library(rms)
library(ggplot2)
library(dplyr)

out_dir <- "output"
train <- read.csv(file.path(out_dir, "SDPH_train_imputed.csv"))
valid <- read.csv(file.path(out_dir, "SDPH_valid_imputed.csv"))
full_data <- rbind(train, valid) # 全量队列 130,341

dd <- datadist(full_data)
options(datadist="dd")

# 1. Linear Logistic (OR per unit / SD)
fit_linear <- lrm(aki ~ alb_cr_ratio + age + sex_female + glucose, data=full_data)
cat("Adjusted OR (per unit):", exp(coef(fit_linear)["alb_cr_ratio"]), "\n")
sd_sacr <- sd(full_data$alb_cr_ratio)
cat("Adjusted OR (per SD):", exp(coef(fit_linear)["alb_cr_ratio"] * sd_sacr), "\n")

# 2. RCS Curve (3 knots)
fit_rcs <- lrm(aki ~ rcs(alb_cr_ratio, 3) + age + sex_female + glucose, data=full_data)
print(anova(fit_rcs)) # 查看非线性 P 值

# 3. Plot RCS (OR=1 at sACR=5)
dd$limits["Adjust to","alb_cr_ratio"] <- 5
options(datadist="dd")
fit_plot <- update(fit_rcs)
plot_data <- Predict(fit_plot, alb_cr_ratio, ref.zero=TRUE, fun=exp)

p_rcs <- ggplot(plot_data) +
  geom_hline(yintercept=1, linetype="dashed", color="gray") +
  geom_ribbon(aes(x=alb_cr_ratio, ymin=lower, ymax=upper), fill="#FF6B6B", alpha=0.2) +
  geom_line(aes(x=alb_cr_ratio, y=yhat), color="#FF6B6B", linewidth=1.2) +
  labs(x="Preoperative sACR", y="Adjusted Odds Ratio (95% CI)") +
  theme_bw() + coord_cartesian(xlim=c(2, 15), ylim=c(0, 3))

ggsave(file.path(out_dir, "Fig5D_RCS_Curve.png"), p_rcs, width=6, height=5, dpi=300)
cat("07 Done.\n")
