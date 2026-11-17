library(magick)

#### Digitalize Weber length and scale bar with legend
"digitalize" <- function(f, dir){
	#--> f is the name of the image
	#--> dir is the directory where are stored the images

	print(paste("Digitalization of", f))
	f <- paste0(dir, "/", f)
	img <- image_read(f)
	plot(img)

	# Fill legend
	cat("What is the scale (in mm - convert if necessary // write 0 if legend is absent)", "\n")
	val <- as.numeric(readLines(n = 1))

	if(val == 0 | is.na(val)){
		val <- NA
		pts <- rep(NA, 4)
	}	else{
			# Digitalize scale bar
			print("Digitalize scale bar with 2 points")
			pts <- locator(2)
			pts <- do.call("cbind", pts)
			# points(pts, pch = "+", cex = 2, col = "red")
			segments(pts[1], pts[3], pts[2], pts[4], col = "red", lwd = 0.5)
		}

	res <- c(val, pts)

	# Digitalize WL
	print("Digitalize WL with 2 points (click right if not accessible)")
	pts <- locator(2)
	if(length(unlist(pts)) != 4){
		pts <- rep(NA, 4)
	}	else{
			pts <- do.call("cbind", pts)
			# points(pts, pch = "+", cex = 2, col = "yellow")
			segments(pts[1], pts[3], pts[2], pts[4], col = "yellow", lwd = 0.5)
		}
		
	res <- c(res, pts)
	names(res) <- c("scale", "X1_scale", "X2_scale", "Y1_scale", "Y2_scale", "X1_WL", "X2_WL", "Y1_WL", "Y2_WL")
return(res)
}


#### Exemple
### One specimen
s <- "anic32-015672-1"
# dir <- "Y:/epfl/digitalized/original"
dir <- "Z:/epfl/Morphology/images/original"

f <- paste0(s, "_p_1.jpg")

f <- "casent0012835_p_1.jpg"


digitalize(f, dir)

### Many specimens (2 here)
fil <- list.files(dir)
fil <- basename(fil)

tab <- NULL

for(f in fil[1:500]){
	res <- digitalize(f, dir)
	tab <- rbind.data.frame(tab, res)
	names(tab) <- names(res)
}

tab1 <- tab

row.names(tab) <- fil[1:500]
write.table(tab, "WL_digitalized.txt")
