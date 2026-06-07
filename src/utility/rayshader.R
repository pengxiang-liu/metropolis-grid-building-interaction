# ---------------------------------------------------------------------------- #
library(sf)
library(glue)
library(tidyverse)
library(rayshader)
library(colorspace)
library(raster)
library(stars)
library(MetBrewer)

# city list
city_list <- c(
  "Beijing", "Chicago", "Hong_Kong", "London", "Los_Angeles", "Melbourne",
  "New_York", "Paris", "Shanghai", "Singapore", "Tokyo", "Toronto"
)

for (city_name in city_list) {
  # print
  print(city_name)
  
  # setup path
  fp_prj <- file.path(getwd(), glue("../.."))
  fp_pkg <- file.path(fp_prj, glue("data/{city_name}/decoration/geodata/rayshader.gpkg"))
  fp_bnd <- file.path(fp_prj, glue("data/{city_name}/collection/boundary/{city_name}.geojson"))
  fp_dmp <- file.path(fp_prj, glue("data/{city_name}/decoration/imagery/rayshader"))
  
  if (!dir.exists(fp_dmp)) {
    # If it doesn't exist, create it
    dir.create(fp_dmp, recursive = TRUE)
  }
  
  # output image paths
  seasonal_fields <- tibble::tribble(
    ~field,          ~flex_type, ~season,   ~outfile,
    "grid_spring",   "grid",     "SPRING",  file.path(fp_dmp, glue("{city_name} (GRID SPRING).png")),
    "grid_summer",   "grid",     "SUMMER",  file.path(fp_dmp, glue("{city_name} (GRID SUMMER).png")),
    "grid_autumn",   "grid",     "AUTUMN",  file.path(fp_dmp, glue("{city_name} (GRID AUTUMN).png")),
    "grid_winter",   "grid",     "WINTER",  file.path(fp_dmp, glue("{city_name} (GRID WINTER).png")),
    "fuel_spring",   "fuel",     "SPRING",  file.path(fp_dmp, glue("{city_name} (FUEL SPRING).png")),
    "fuel_summer",   "fuel",     "SUMMER",  file.path(fp_dmp, glue("{city_name} (FUEL SUMMER).png")),
    "fuel_autumn",   "fuel",     "AUTUMN",  file.path(fp_dmp, glue("{city_name} (FUEL AUTUMN).png")),
    "fuel_winter",   "fuel",     "WINTER",  file.path(fp_dmp, glue("{city_name} (FUEL WINTER).png"))
  )
  
  grid_fields <- seasonal_fields$field[seasonal_fields$flex_type == "grid"]
  fuel_fields <- seasonal_fields$field[seasonal_fields$flex_type == "fuel"]
  
  # load the heat-map data
  data <- st_read(fp_pkg)
  
  # load the city boundary and set crs
  boundary <- st_read(fp_bnd)
  boundary <- st_transform(boundary, crs = st_crs(data))
  
  # do intersection on data to limit data within the city boundary
  st_city <- st_intersection(data, boundary)
  
  # check that all required fields exist
  missing_fields <- setdiff(seasonal_fields$field, names(st_city))
  if (length(missing_fields) > 0) {
    stop(glue("The following required field(s) are missing in the data: {paste(missing_fields, collapse = ', ')}"))
  }
  
  # define aspect ratio based on bounding box
  bbox <- st_bbox(st_city)
  xmin_ymin <- st_point(c(bbox[["xmin"]], bbox[["ymin"]])) |> 
    st_sfc(crs = st_crs(data))
  xmax_ymin <- st_point(c(bbox[["xmax"]], bbox[["ymin"]])) |> 
    st_sfc(crs = st_crs(data))
  xmin_ymax <- st_point(c(bbox[["xmin"]], bbox[["ymax"]])) |> 
    st_sfc(crs = st_crs(data))
  xmax_ymax <- st_point(c(bbox[["xmax"]], bbox[["ymax"]])) |> 
    st_sfc(crs = st_crs(data))
  
  # handle conditions of width or height being the longer side
  w <- st_distance(xmin_ymin, xmax_ymin)  # width
  h <- st_distance(xmin_ymin, xmin_ymax)  # height
  if (w > h) {
    w_ratio <- 1
    h_ratio <- h / w
  } else {
    w_ratio <- 1
    h_ratio <- w / h
  }
  
  # convert to raster so we can then convert to matrix
  size <- 1000
  nx <- floor(size * w_ratio)
  ny <- floor(size * h_ratio)
  
  st_city_rasterized <- st_rasterize(
    st_city, nx = nx, ny = ny
  )
  
  # convert all seasonal raster layers to matrices
  seasonal_mats <- purrr::map(
    seasonal_fields$field,
    \(field_name) {
      matrix(
        st_city_rasterized[[field_name]],
        nrow = nx,
        ncol = ny
      )
    }
  )
  names(seasonal_mats) <- seasonal_fields$field
  
  # create color palette
  colormap <- met.brewer("OKeeffe1")
  swatchplot(colormap[6:1], colormap[6:11])  # visualize
  cmap_grid <- colormap[6:11]
  cmap_fuel <- colormap[6:1]
  texture_grid <- grDevices::colorRampPalette(cmap_grid, bias = 1)(256)
  texture_fuel <- grDevices::colorRampPalette(cmap_fuel, bias = 1)(256)
  swatchplot(texture_grid, texture_fuel)
  
  # Use one common zscale so all seasonal maps are directly comparable.
  # The first four fields follow the original grid_flex style; the last four fields follow the original fuel_flex style.
  max_height <- max(unlist(purrr::map(seasonal_mats, \(mat) max(mat, na.rm = TRUE))), na.rm = TRUE)
  zscale_common <- max_height / 500
  
  # extract all polygon coordinates once
  boundary_coords_list <- st_coordinates(boundary)
  
  # get unique polygon IDs
  tag <- "L1"
  for (i in 1:3) {
    unique_ids <- unique(boundary_coords_list[, glue("L{i}")])
    if (length(unique_ids) > 1) {
      tag <- glue("L{i}")
      break
    }
  }
  polygon_ids <- unique(boundary_coords_list[, tag])
  
  # helper function to render one seasonal layer
  render_seasonal_layer <- function(mat, texture, outfile, zscale) {
    mat |> 
      height_shade(texture = texture) |> 
      plot_3d(heightmap = mat,
              zscale = zscale,
              solid = FALSE,
              shadowdepth = 0)
    
    # camera settings
    render_camera(theta = 0, phi = 60, zoom = .85)
    
    # draw each polygon boundary
    for (poly_id in polygon_ids) {
      # extract coordinates for this polygon
      poly_coords <- boundary_coords_list[boundary_coords_list[, tag] == poly_id, ]
      
      # convert to matrix coordinate system
      render_path(extent = bbox,
                  lat = poly_coords[, 2],
                  long = poly_coords[, 1],
                  altitude = 0,  # no altitude
                  zscale = zscale,
                  color = "black",
                  linewidth = 3)
    }
    
    # render in high quality
    {
      start_time <- Sys.time()
      cat(crayon::cyan(start_time), "\n")
      cat(crayon::cyan(glue("Rendering: {outfile}")), "\n")
      
      if (!file.exists(outfile)) {
        png::writePNG(matrix(1), target = outfile)
      }
      
      render_highquality(
        filename = outfile,
        interactive = FALSE,
        lightaltitude = c(20, 80),
        lightcolor = c("white", "white"),
        lightintensity = c(500, 300),
        samples = 1024,
        width = 1000,
        height = 1000
      )
      
      end_time <- Sys.time()
      diff <- end_time - start_time
      cat(crayon::cyan(diff), "\n")
    }
    
    # close image
    rgl::close3d()
  }
  
  # ---------------------------------------------------------------------------- #
  # plot seasonal grid-based and fuel-based flexibility in 3D
  for (i in seq_len(nrow(seasonal_fields))) {
    field_name <- seasonal_fields$field[i]
    flex_type <- seasonal_fields$flex_type[i]
    outfile <- seasonal_fields$outfile[i]
    
    texture <- if (flex_type == "grid") texture_grid else texture_fuel
    
    render_seasonal_layer(
      mat = seasonal_mats[[field_name]],
      texture = texture,
      outfile = outfile,
      zscale = zscale_common
    )
  }
}