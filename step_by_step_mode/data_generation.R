# =========================
# SAR simulation on 10x10 grid (queen)
# Output: 10 folders (rho0.0 ... rho0.9), each with 1000 csv files
# =========================

# Packages
suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(Matrix)
})

# -------------------------
# 0) Output base directory
# -------------------------
args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("--file=", args, value = TRUE)
if (length(file_arg) > 0) {
  script_path <- normalizePath(sub("--file=", "", file_arg))
  project_root <- normalizePath(file.path(dirname(script_path), ".."))
} else {
  project_root <- normalizePath(file.path(getwd(), ".."))
}
base_dir <- file.path(project_root, "monte_carlo_from_R")
dir.create(base_dir, recursive = TRUE, showWarnings = FALSE)

# -------------------------
# 1) Build a 10x10 grid (polygons)
# -------------------------
# A simple unit-square extent; coordinates are arbitrary for simulation
bbox <- st_bbox(c(xmin = 0, ymin = 0, xmax = 10, ymax = 10), crs = NA)

grid_polygons <- st_make_grid(
  st_as_sfc(bbox),
  n = c(10, 10),
  what = "polygons"
) |> st_as_sf()

grid_polygons$ID <- seq_len(nrow(grid_polygons))

# Centroids (useful for saving coords)
cent <- st_coordinates(st_centroid(grid_polygons))
grid_polygons$cx <- cent[, 1]
grid_polygons$cy <- cent[, 2]

n <- nrow(grid_polygons)  # should be 100

# -------------------------
# 2) Queen neighbors + row-standardized W
# -------------------------
nb <- poly2nb(grid_polygons, queen = TRUE)

# Row-standardized weights matrix (dense)
W_dense <- nb2mat(nb, style = "W", zero.policy = TRUE)

# Use sparse matrix for fast solve
W <- Matrix(W_dense, sparse = TRUE)

# Identity
I_n <- Diagonal(n)

# -------------------------
# 3) Simulation settings
# -------------------------
rhos  <- seq(0.0, 0.9, by = 0.1)
seeds <- 1:1000

# Error std = 0.1
eps_sd <- 0.1

# -------------------------
# 4) Main loop: generate & save
# -------------------------
for (rho in rhos) {
  
  rho_tag <- sprintf("rho%.1f", rho)
  out_dir <- file.path(base_dir, rho_tag)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  
  # Precompute (I - rho W) factorization once per rho (faster than solve each seed)
  A <- I_n - rho * W
  
  # Optional: check invertibility / numerical stability
  # For row-standardized W, rho in [0, 0.9] is usually fine
  A_fac <- tryCatch({
    # LU factorization
    lu(A)
  }, error = function(e) {
    stop(sprintf("Matrix (I - rho W) not factorable at rho=%.1f: %s", rho, e$message))
  })
  
  message("Generating datasets for ", rho_tag, " ...")
  
  for (seed in seeds) {
    set.seed(seed)
    
    X1 <- runif(n, 0, 1)
    X2 <- runif(n, 0, 1)
    X3 <- runif(n, 0, 1)
    eps <- rnorm(n, mean = 0, sd = eps_sd)
    
    rhs <- X1 + X2 + X3 + eps
    
    # Solve (I - rho W) * Y = rhs
    # Using LU factorization:
    Y <- solve(A_fac, rhs)
    
    # Save as CSV (ID + centroid coords + Xs + eps + Y)
    df_out <- data.frame(
      ID  = grid_polygons$ID,
      x_coord  = floor(grid_polygons$cx),
      y_coord  = floor(grid_polygons$cy),
      x1  = X1,
      x2  = X2,
      x3  = X3,
      eps = eps,
      Y   = as.numeric(Y)
    )
    
    f_out <- file.path(out_dir, sprintf("seed_%04d.csv", seed))
    write.csv(df_out, f_out, row.names = FALSE)
  }
}

message("Done! Output in: ", base_dir)
