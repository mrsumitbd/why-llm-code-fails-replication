# RQ1 primary inferential model (proposed 2026-11-14): per outcome category, a logistic GLMM
# with crossed random intercepts for repo and target, fitted by Laplace (lme4::glmer);
# rare categories (fewer than MIN_REF events in the reference model) use Firth's
# penalised logistic regression (logistf) with repo-cluster bootstrap CIs and contrast SEs
# instead (N_BOOT, default 1000). Target-level covariates (granularity, deps) are poorly
# identified when the target SD is large; report their GEE marginal estimates too.
# Pairwise model contrasts: emmeans on the logit scale, Holm across all contrasts x categories.
#
#   Rscript scripts/analysis/rq1_glmm.R runs/rq1/test/outcomes.csv runs/rq1/test
# Needs: install.packages(c("lme4", "logistf", "emmeans", "jsonlite"))
suppressPackageStartupMessages({
  library(lme4); library(logistf); library(emmeans); library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1], stringsAsFactors = FALSE)
out <- args[2]
models <- c("qwen25-coder-7b", "deepseek-coder-6.7b", "codellama-7b", "llama31-8b", "starcoder2-7b")
df$model <- factor(df$model, levels = models)
df$granularity <- factor(df$granularity, levels = c("class", "function"))
df$deps <- factor(df$deps, levels = c("few", "many"))
cats <- c("pass", "wrong_behaviour", "runtime:raised_in_generated",
          "runtime:deeper_via_generated", "runtime:outside_generated", "syntax:genuine",
          "repetition_loop", "timeout")
MIN_EVENTS <- 20
MIN_REF <- 10
N_BOOT <- as.integer(Sys.getenv("N_BOOT", "1000"))
res <- list(); contr <- list()
for (cat in cats) {
  df$y <- as.integer(df$outcome == cat)
  if (sum(df$y) < MIN_EVENTS) next
  ref_events <- sum(df$y[df$model == models[1]])
  min_model <- min(tapply(df$y, df$model, sum))
  if (ref_events >= MIN_REF && min_model >= 5) {
    fit <- glmer(y ~ model + granularity + deps + (1 | repo) + (1 | target_id), data = df,
                 family = binomial, control = glmerControl(optimizer = "bobyqa",
                                                           optCtrl = list(maxfun = 2e5)))
    ci <- confint(fit, parm = "beta_", method = "Wald")
    est <- fixef(fit)
    vc <- as.data.frame(VarCorr(fit))
    em <- emmeans(fit, ~ model)
    pw <- as.data.frame(pairs(em, adjust = "none"))
    pw$method <- "glmer_emmeans"
    res[[cat]] <- list(method = "glmer_laplace", events = sum(df$y),
                       singular = isSingular(fit),
                       or = setNames(as.list(exp(est[-1])), names(est)[-1]),
                       or_lo = setNames(as.list(exp(ci[-1, 1])), names(est)[-1]),
                       or_hi = setNames(as.list(exp(ci[-1, 2])), names(est)[-1]),
                       re_sd = setNames(as.list(vc$sdcor), vc$grp))
  } else {
    fit <- logistf(y ~ model + granularity + deps, data = df)
    b <- coef(fit)
    # repo-cluster bootstrap: resample repos with replacement, refit, keep coefficients
    set.seed(20261114)
    repos <- unique(df$repo)
    by_repo <- split(seq_len(nrow(df)), df$repo)
    boot <- t(replicate(N_BOOT, {
      pick <- sample(repos, length(repos), replace = TRUE)
      d <- df[unlist(by_repo[pick], use.names = FALSE), ]
      bb <- tryCatch(coef(logistf(y ~ model + granularity + deps, data = d,
                                  pl = FALSE)), error = function(e) rep(NA, length(b)))
      bb[names(b)]
    }))
    boot <- boot[complete.cases(boot), , drop = FALSE]
    lo <- apply(boot, 2, quantile, 0.025); hi <- apply(boot, 2, quantile, 0.975)
    res[[cat]] <- list(method = "firth_cluster_bootstrap", events = sum(df$y),
                       n_boot = nrow(boot),
                       or = setNames(as.list(exp(b[-1])), names(b)[-1]),
                       or_lo = setNames(as.list(exp(lo[-1])), names(b)[-1]),
                       or_hi = setNames(as.list(exp(hi[-1])), names(b)[-1]),
                       note = "no random effects; percentile CIs from a repo-cluster bootstrap")
    # pairwise contrasts: Wald z with the bootstrap covariance. A model with zero events
    # has a Firth coefficient that barely moves across resamples, so its bootstrap SE
    # collapses (dev 2026-11-15: p = 1e-50 for 0 vs 23 events). Pairs involving a
    # zero-event model therefore use Fisher's exact test on generation counts instead
    # (ignores repo clustering; reported as method = "fisher_zero_cell").
    V <- cov(boot)
    ev <- tapply(df$y, df$model, sum); nn <- tapply(df$y, df$model, length)
    pw <- do.call(rbind, combn(models, 2, simplify = FALSE, FUN = function(p) {
      L <- setNames(rep(0, length(b)), names(b))
      if (p[1] != models[1]) L[paste0("model", p[1])] <- 1
      if (p[2] != models[1]) L[paste0("model", p[2])] <- L[paste0("model", p[2])] - 1
      e <- sum(L * b); se <- sqrt(drop(t(L) %*% V %*% L))
      if (min(ev[p]) == 0) {
        tab <- matrix(c(ev[p], nn[p] - ev[p]), 2)
        return(data.frame(contrast = paste(p[1], "-", p[2]), estimate = e, SE = NA,
                          p.value = fisher.test(tab)$p.value, method = "fisher_zero_cell"))
      }
      data.frame(contrast = paste(p[1], "-", p[2]), estimate = e, SE = se,
                 p.value = 2 * pnorm(-abs(e / se)), method = "firth_boot_wald")
    }))
  }
  pw$category <- cat
  contr[[cat]] <- pw[, c("category", "contrast", "estimate", "SE", "p.value", "method")]
}
allc <- do.call(rbind, contr)
allc$p.holm <- p.adjust(allc$p.value, "holm")
allc$or <- exp(allc$estimate)
dir.create(out, showWarnings = FALSE, recursive = TRUE)
write.csv(allc, file.path(out, "glmm_contrasts.csv"), row.names = FALSE)
write_json(res, file.path(out, "glmm.json"), auto_unbox = TRUE, digits = 6, pretty = TRUE)
print(allc[allc$p.holm < 0.05, c("category", "contrast", "or", "p.holm", "method")])
