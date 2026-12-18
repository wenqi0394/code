args <- commandArgs(trailingOnly = TRUE)

suppressPackageStartupMessages(library(mclust))

input_path <- args[[1]]
output_path <- args[[2]]
n_clusters <- as.integer(args[[3]])
base_seed <- as.integer(args[[4]])
n_starts <- if (length(args) >= 5) as.integer(args[[5]]) else 10L
diagnostics_path <- if (length(args) >= 6) args[[6]] else ""
selection_method <- if (length(args) >= 7) tolower(args[[7]]) else "stability"

embedding <- as.matrix(read.csv(input_path, header = FALSE, check.names = FALSE))
storage.mode(embedding) <- "double"
# Deterministic, distinct seeds derived from base_seed. Mclust uses each seed
# for its default hierarchical initialization/subset selection.
seed_modulus <- as.double(.Machine$integer.max)
random_seeds <- as.integer(
  (as.double(base_seed) + (seq_len(n_starts) - 1) * 104729) %% seed_modulus
)

run_starts <- function(model_name) {
  diagnostics <- data.frame(
    start_index = seq_len(n_starts),
    random_seed = random_seeds,
    attempted_model = rep(model_name, n_starts),
    success = FALSE,
    model_name = rep("", n_starts),
    n_clusters = rep(n_clusters, n_starts),
    bic = rep(NA_real_, n_starts),
    loglik = rep(NA_real_, n_starts),
    icl = rep(NA_real_, n_starts),
    smallest_cluster = rep(NA_integer_, n_starts),
    largest_cluster = rep(NA_integer_, n_starts),
    largest_cluster_share = rep(NA_real_, n_starts),
    selected = FALSE,
    error = rep("", n_starts),
    stability_mean_ari = rep(NA_real_, n_starts),
    stability_median_ari = rep(NA_real_, n_starts),
    stability_min_ari = rep(NA_real_, n_starts),
    selection_method = rep(selection_method, n_starts),
    stringsAsFactors = FALSE
  )
  classifications <- vector("list", n_starts)

  for (start_index in seq_len(n_starts)) {
    current_seed <- random_seeds[[start_index]]
    set.seed(current_seed)
    fit <- tryCatch(
      Mclust(
        embedding,
        G = n_clusters,
        modelNames = model_name,
        verbose = FALSE
      ),
      error = function(condition) condition
    )

    if (inherits(fit, "error")) {
      diagnostics$error[[start_index]] <- conditionMessage(fit)
      next
    }
    if (is.null(fit$classification) || length(fit$classification) != nrow(embedding)) {
      diagnostics$error[[start_index]] <- "Mclust returned invalid labels"
      next
    }

    diagnostics$success[[start_index]] <- TRUE
    diagnostics$model_name[[start_index]] <- as.character(fit$modelName)
    diagnostics$bic[[start_index]] <- as.numeric(fit$bic)[[1]]
    diagnostics$loglik[[start_index]] <- as.numeric(fit$loglik)[[1]]
    diagnostics$icl[[start_index]] <- if (!is.null(fit$icl)) {
      as.numeric(fit$icl)[[1]]
    } else {
      positive_probabilities <- fit$z[fit$z > 0]
      as.numeric(fit$bic)[[1]] + 2 * sum(
        positive_probabilities * log(positive_probabilities)
      )
    }
    classification <- as.integer(fit$classification)
    cluster_sizes <- tabulate(classification, nbins = n_clusters)
    diagnostics$smallest_cluster[[start_index]] <- min(cluster_sizes)
    diagnostics$largest_cluster[[start_index]] <- max(cluster_sizes)
    diagnostics$largest_cluster_share[[start_index]] <- (
      max(cluster_sizes) / length(classification)
    )
    classifications[[start_index]] <- classification
  }
  list(diagnostics = diagnostics, classifications = classifications)
}

primary <- run_starts("EEE")
diagnostics <- primary$diagnostics
classifications <- primary$classifications
if (!any(diagnostics$success)) {
  fallback <- run_starts("VII")
  diagnostics <- rbind(diagnostics, fallback$diagnostics)
  classifications <- c(classifications, fallback$classifications)
}
if (!any(diagnostics$success)) {
  fallback <- run_starts("EII")
  diagnostics <- rbind(diagnostics, fallback$diagnostics)
  classifications <- c(classifications, fallback$classifications)
}

successful <- which(diagnostics$success)
if (length(successful) == 1L) {
  only <- successful[[1]]
  diagnostics$stability_mean_ari[[only]] <- 1
  diagnostics$stability_median_ari[[only]] <- 1
  diagnostics$stability_min_ari[[only]] <- 1
} else {
  pairwise_ari <- matrix(1, nrow = length(successful), ncol = length(successful))
  for (left in seq_len(length(successful) - 1L)) {
    for (right in (left + 1L):length(successful)) {
      score <- adjustedRandIndex(
        classifications[[successful[[left]]]],
        classifications[[successful[[right]]]]
      )
      pairwise_ari[left, right] <- score
      pairwise_ari[right, left] <- score
    }
  }
  for (position in seq_along(successful)) {
    start_index <- successful[[position]]
    peer_scores <- pairwise_ari[position, -position]
    diagnostics$stability_mean_ari[[start_index]] <- mean(peer_scores)
    diagnostics$stability_median_ari[[start_index]] <- median(peer_scores)
    diagnostics$stability_min_ari[[start_index]] <- min(peer_scores)
  }
}

if (selection_method == "stability") {
  ranking <- order(
    -diagnostics$stability_mean_ari[successful],
    -diagnostics$stability_median_ari[successful],
    -diagnostics$bic[successful],
    -diagnostics$loglik[successful],
    diagnostics$start_index[successful],
    na.last = TRUE
  )
} else {
  ranking <- order(
    -diagnostics$bic[successful],
    -diagnostics$loglik[successful],
    diagnostics$start_index[successful],
    na.last = TRUE
  )
}

selected_start <- successful[[ranking[[1]]]]
diagnostics$selected[[selected_start]] <- TRUE

write.table(
  classifications[[selected_start]],
  output_path,
  sep = ",",
  row.names = FALSE,
  col.names = FALSE
)
if (nzchar(diagnostics_path)) {
  write.csv(diagnostics, diagnostics_path, row.names = FALSE)
}
