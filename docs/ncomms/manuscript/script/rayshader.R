# ----------------------------------------------------------------------- #
# Render seasonal flexibility maps from the manuscript GeoPackages.

suppressPackageStartupMessages({
    library(sf)
    library(stars)
    library(rayshader)
})

CITY_LIST <- c(
    "Beijing", "Chicago", "Hong_Kong", "London", "Los_Angeles", "Melbourne",
    "New_York", "Paris", "Shanghai", "Singapore", "Tokyo", "Toronto"
)
SEASONS <- c("spring", "summer", "autumn", "winter")
ENERGY_TYPES <- c("grid", "fuel")
ATTR_KEYS <- paste(
    rep(ENERGY_TYPES, each = length(SEASONS)),
    rep(SEASONS, times = length(ENERGY_TYPES)),
    sep = "_"
)

RASTER_SIZE <- 200L
CANVAS_SIZE <- 800L
RENDER_SAMPLES <- 512L
CAMERA_THETA <- 0
CAMERA_PHI <- 60
FRAME_MARGIN <- 0.05
TARGET_MAGNIFICATION <- 1.18


# ----------------------------------------------------------------------- #
# Read and rasterize the seasonal layers for one city.
read_city_raster <- function(city, fp_pkg, fp_bnd) {
    layer_map <- st_read(fp_pkg, quiet = TRUE)
    missing_fields <- setdiff(ATTR_KEYS, names(layer_map))
    if (length(missing_fields) > 0) {
        stop(
            sprintf("%s: missing fields %s", city,
                    paste(missing_fields, collapse = ", ")),
            call. = FALSE
        )
    }

    layer_bnd <- st_read(fp_bnd, quiet = TRUE)
    layer_bnd <- st_transform(layer_bnd, st_crs(layer_map))
    layer_map <- layer_map[ATTR_KEYS]
    st_agr(layer_map) <- "constant"
    layer_city <- st_intersection(layer_map, st_geometry(layer_bnd))

    bbox <- st_bbox(layer_city)
    width <- bbox[["xmax"]] - bbox[["xmin"]]
    height <- bbox[["ymax"]] - bbox[["ymin"]]
    spans <- c(width, height)
    if (any(!is.finite(spans) | spans <= 0)) {
        stop(sprintf("Invalid raster extent for %s", city), call. = FALSE)
    }
    raster_dims <- pmax(2L, round(RASTER_SIZE * spans / max(spans)))
    raster_city <- st_rasterize(
        layer_city, nx = raster_dims[[1]], ny = raster_dims[[2]]
    )
    list(raster = raster_city, boundary = layer_bnd)
}

# Give the absolute cell values one common scale across the eight layers.
normalize_heights <- function(heightmaps, height_limit, city) {
    field_maxima <- vapply(names(heightmaps), function(attr_key) {
        heightmap <- heightmaps[[attr_key]]
        if (any(is.infinite(heightmap)) || !any(is.finite(heightmap))) {
            stop(
                sprintf("Invalid raster values for %s (%s)", city, attr_key),
                call. = FALSE
            )
        }
        max(abs(heightmap), na.rm = TRUE)
    }, numeric(1))

    city_max <- max(field_maxima)
    if (city_max == 0) {
        return(heightmaps)
    }
    lapply(heightmaps, function(heightmap) {
        (abs(heightmap) / city_max) * height_limit
    })
}


# ----------------------------------------------------------------------- #
# Set up the city outline and the shared scene bounds.
prepare_city_view <- function(raster_city, layer_bnd, height_limit) {
    raster_dims <- dim(raster_city)
    shadow_width <- max(floor(min(raster_dims) / 10), 5)
    ground_depth <- -1
    pixel_centers <- c(
        range(st_get_dimension_values(raster_city, "x")),
        range(st_get_dimension_values(raster_city, "y"))
    )

    # Cast the exterior and interior rings to individual paths.
    rings <- st_cast(st_boundary(st_geometry(layer_bnd)), "LINESTRING")
    paths <- render_path(
        lat = rings,
        extent = pixel_centers,
        heightmap = raster_city[[1]],
        altitude = 0,
        return_coords = TRUE
    )

    vertices <- do.call(rbind, paths)
    half_width <- raster_dims[[1]] / 2
    half_depth <- raster_dims[[2]] / 2
    # Pad the frame for the outer half cells and the outline stroke.
    extent_x <- range(-half_width, half_width, vertices[, 1]) + c(-1, 1)
    extent_z <- range(-half_depth, half_depth, vertices[, 3]) + c(-1, 1)
    corners <- as.matrix(expand.grid(
        x = extent_x,
        y = c(ground_depth, 0, height_limit),
        z = extent_z
    ))

    # Anchor the scene bounds around the shadow plane and height limit.
    span_x <- max(half_width + shadow_width + 1, abs(extent_x))
    span_z <- max(half_depth + shadow_width + 1, abs(extent_z))
    anchors <- cbind(
        c(-span_x, span_x), c(ground_depth, height_limit), c(-span_z, span_z)
    )
    list(
        paths = paths,
        corners = corners,
        anchors = anchors,
        shadow_width = shadow_width,
        ground_depth = ground_depth
    )
}

position_camera <- function(view, camera, fp_out) {
    if (is.null(camera)) {
        render_camera(
            theta = CAMERA_THETA, phi = CAMERA_PHI, zoom = 1, fov = 0
        )
        xy <- rgl::rgl.user2window(view$corners)[, 1:2, drop = FALSE]
        frame_extent <- max(abs(xy - 0.5))
        safe_magnification <- (0.5 - FRAME_MARGIN) / frame_extent
        # The rgl zoom parameter scales the viewport.
        zoom <- 1 / min(TARGET_MAGNIFICATION, safe_magnification)
    } else {
        zoom <- camera$zoom
    }
    render_camera(
        theta = CAMERA_THETA, phi = CAMERA_PHI, zoom = zoom, fov = 0
    )

    projection <- rgl::rgl.user2window(view$corners)
    xy <- projection[, 1:2, drop = FALSE]
    depth <- projection[, 3]
    tolerance <- 1e-7
    lower <- FRAME_MARGIN - tolerance
    upper <- 1 - FRAME_MARGIN + tolerance
    if (!all(is.finite(projection)) || any(xy < lower | xy > upper) ||
        any(depth < 0 | depth > 1)) {
        stop(
            sprintf("Scene is outside the safe frame for %s", basename(fp_out)),
            call. = FALSE
        )
    }
    if (is.null(camera)) {
        return(list(zoom = zoom, xy = xy))
    }
    if (max(abs(xy - camera$xy)) * CANVAS_SIZE >= 1) {
        stop(
            sprintf("Camera framing shifted for %s", basename(fp_out)),
            call. = FALSE
        )
    }
    camera
}


# ----------------------------------------------------------------------- #
# Draw each valid cell with a flat top and only the exposed sides.
add_flat_columns <- function(heightmap, fp_texture) {
    nx <- nrow(heightmap)
    nz <- ncol(heightmap)
    cells <- which(is.finite(heightmap), arr.ind = TRUE)
    heights <- heightmap[cells]
    x <- cells[, 1] - (nx + 1) / 2
    z <- cells[, 2] - (nz + 1) / 2
    corners <- list(
        cbind(x - 0.5, heights, z - 0.5), cbind(x - 0.5, heights, z + 0.5),
        cbind(x + 0.5, heights, z + 0.5), cbind(x + 0.5, heights, z - 0.5)
    )

    # Missing neighbors and cells beyond the raster have zero height.
    padded <- matrix(0, nrow = nx + 2L, ncol = nz + 2L)
    padded[cells + 1L] <- heights
    edges <- rbind(c(-1L, 0L), c(0L, 1L), c(1L, 0L), c(0L, -1L))
    faces <- list(list(corners = corners, cells = seq_along(heights), normal = c(0, 1, 0)))
    for (edge in seq_len(nrow(edges))) {
        dx <- edges[edge, 1]
        dz <- edges[edge, 2]
        neighbor <- padded[cbind(cells[, 1] + 1L + dx, cells[, 2] + 1L + dz)]
        exposed <- which(heights > neighbor)
        next_edge <- edge %% length(corners) + 1L
        top_start <- corners[[edge]][exposed, , drop = FALSE]
        top_end <- corners[[next_edge]][exposed, , drop = FALSE]
        bottom_start <- top_start
        bottom_end <- top_end
        bottom_start[, 2] <- neighbor[exposed]
        bottom_end[, 2] <- neighbor[exposed]
        faces[[edge + 1L]] <- list(
            corners = list(top_end, top_start, bottom_start, bottom_end),
            cells = exposed,
            normal = c(dx, 0, dz)
        )
    }

    # Put the same texel on all four vertices of each face.
    face_cells <- unlist(lapply(faces, function(face) face$cells))
    face_index <- seq_along(face_cells)
    n_faces <- length(face_index)
    vertices <- do.call(rbind, lapply(seq_along(corners), function(i) {
        do.call(rbind, lapply(faces, function(face) face$corners[[i]]))
    }))
    normals <- do.call(rbind, lapply(faces, function(face) {
        n <- length(face$cells)
        matrix(rep(face$normal, each = n), nrow = n, ncol = 3L)
    }))
    uv <- cbind((cells[, 1] - 0.5) / nx, 1 - (cells[, 2] - 0.5) / nz)
    indices <- rbind(
        c(face_index, face_index),
        c(face_index + n_faces, face_index + 2L * n_faces),
        c(face_index + 2L * n_faces, face_index + 3L * n_faces)
    )
    rgl::triangles3d(
        vertices, indices = indices,
        texcoords = uv[rep(face_cells, times = 4L), , drop = FALSE],
        normals = normals[rep(face_index, times = 4L), , drop = FALSE],
        texture = fp_texture, color = "white", lit = FALSE,
        back = "culled", tag = "surface_tris"
    )
}


# ----------------------------------------------------------------------- #
# Render one seasonal layer with the warm white ground and soft lighting.
render_seasonal_layer <- function(heightmap, texture, view, camera, fp_out) {
    color_max <- max(heightmap, na.rm = TRUE)
    shade <- height_shade(
        heightmap,
        texture = texture,
        range = c(0, if (color_max > 0) color_max else 1),
        keep_user_par = FALSE
    )
    fp_texture <- tempfile(fileext = ".png")
    fp_ground <- tempfile(fileext = ".png")
    on.exit(unlink(c(fp_texture, fp_ground)), add = TRUE)
    png::writePNG(shade, fp_texture)
    png::writePNG(matrix(1, nrow = 1L, ncol = 1L), fp_ground)

    device <- rgl::open3d(
        useNULL = TRUE, windowRect = c(0, 0, CANVAS_SIZE, CANVAS_SIZE)
    )
    on.exit(rgl::close3d(device), add = TRUE)
    add_flat_columns(heightmap, fp_texture)
    ground_x <- nrow(heightmap) / 2 + view$shadow_width
    ground_z <- ncol(heightmap) / 2 + view$shadow_width
    # render_highquality() takes the ground height from the tagged plane.
    rgl::quads3d(
        x = c(-ground_x, -ground_x, ground_x, ground_x),
        y = rep(view$ground_depth, 4L),
        z = c(-ground_z, ground_z, ground_z, -ground_z),
        texcoords = rbind(c(0, 0), c(0, 1), c(1, 1), c(1, 0)),
        texture = fp_ground, color = "white", lit = FALSE, tag = "shadow"
    )
    for (path in view$paths) {
        rgl::lines3d(path, color = "#353C42", lwd = 3, tag = "path3d")
    }
    # These points set the scene bounds without appearing in the export.
    rgl::points3d(
        view$anchors, alpha = 0, tag = "camera_bounds", ignoreExtent = FALSE
    )
    camera <- position_camera(view, camera, fp_out)

    message("Rendering ", basename(fp_out))
    fp_tmp <- tempfile(fileext = ".png", tmpdir = dirname(fp_out))
    on.exit(unlink(fp_tmp), add = TRUE)
    render_highquality(
        filename = fp_tmp,
        width = CANVAS_SIZE,
        height = CANVAS_SIZE,
        samples = RENDER_SAMPLES,
        sample_method = "sobol",
        min_variance = 0,
        interactive = FALSE,
        preview = FALSE,
        progress = FALSE,
        ground_material = rayrender::diffuse("#FFFEFC"),
        lightdirection = c(318, 138),
        lightaltitude = c(52, 78),
        lightcolor = c("white", "white"),
        lightintensity = c(500, 170),
        ambient_light = FALSE,
        clamp_value = 4,
        bloom = FALSE,
        line_radius = 0.35
    )
    if (!file.rename(fp_tmp, fp_out)) {
        stop(sprintf("Could not save %s", fp_out), call. = FALSE)
    }
    invisible(camera)
}

render_city <- function(city, fp_pkg, fp_bnd, fp_dmp, textures) {
    city_data <- read_city_raster(city, fp_pkg, fp_bnd)
    raster_city <- city_data$raster
    height_limit <- (max(dim(raster_city)) - 1) / 2
    heightmaps <- setNames(
        lapply(ATTR_KEYS, function(attr_key) raster_city[[attr_key]]),
        ATTR_KEYS
    )
    heightmaps <- normalize_heights(heightmaps, height_limit, city)
    view <- prepare_city_view(raster_city, city_data$boundary, height_limit)

    if (!dir.exists(fp_dmp)) {
        dir.create(fp_dmp, recursive = TRUE)
    }
    camera <- NULL
    for (energy_type in ENERGY_TYPES) {
        for (season in SEASONS) {
            attr_key <- paste(energy_type, season, sep = "_")
            label <- toupper(paste(energy_type, season))
            fp_out <- file.path(fp_dmp, sprintf("%s (%s).png", city, label))
            camera <- render_seasonal_layer(
                heightmaps[[attr_key]], textures[[energy_type]],
                view, camera, fp_out
            )
        }
    }
}


# ----------------------------------------------------------------------- #
# Resolve the project paths and render the requested cities.
render_cities <- function(fp_script, cities = CITY_LIST, fp_dmp = NULL) {
    unknown_cities <- setdiff(cities, CITY_LIST)
    if (length(unknown_cities) > 0) {
        stop(
            sprintf("Unknown cities: %s",
                    paste(unknown_cities, collapse = ", ")),
            call. = FALSE
        )
    }

    fp_dir <- dirname(normalizePath(fp_script, winslash = "/", mustWork = TRUE))
    fp_prj <- normalizePath(
        file.path(fp_dir, "..", "..", "..", ".."),
        winslash = "/", mustWork = TRUE
    )
    fp_geo <- file.path(fp_dir, "..", "data", "geodata", "rayshader")
    if (is.null(fp_dmp)) {
        fp_dmp <- file.path(
            fp_prj, ".tmp", "sandbox", "ncomms", "manuscript", "rayshader"
        )
    }

    grid_colors <- c("#F3F6F7", "#9CBACD", "#39638A", "#163851")
    fuel_colors <- MetBrewer::met.brewer("OKeeffe1")[6:1]
    textures <- list(
        grid = grDevices::colorRampPalette(grid_colors, space = "Lab")(256),
        fuel = grDevices::colorRampPalette(fuel_colors)(256)
    )
    for (city in cities) {
        fp_pkg <- file.path(fp_geo, paste0(city, ".gpkg"))
        fp_bnd <- file.path(
            fp_prj, "data", city, "collection", "boundary",
            paste0(city, ".geojson")
        )
        render_city(city, fp_pkg, fp_bnd, file.path(fp_dmp, city), textures)
    }
}

# Optional positional city names allow partial runs from Rscript.
if (sys.nframe() == 0L) {
    file_arg <- grep("^--file=", commandArgs(), value = TRUE)
    if (length(file_arg) > 0L) {
        fp_script <- sub("^--file=", "", file_arg[[1]])
        cities <- commandArgs(trailingOnly = TRUE)
        if (length(cities) == 0L) {
            cities <- CITY_LIST
        }
        render_cities(fp_script, cities)
    }
} else if (interactive() && rstudioapi::isAvailable()) {
    render_cities(rstudioapi::getSourceEditorContext()$path)
}
