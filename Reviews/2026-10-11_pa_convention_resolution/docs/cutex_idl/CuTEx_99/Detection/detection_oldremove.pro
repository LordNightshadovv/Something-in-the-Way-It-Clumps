; This program identifies sources detected using analysis of the second derivatives of the images. 
; Last Version 2010/03/31
;
; dir    : input file directory (image files)
; a1     : name of file
; nsigma : detection threshold
; outdir : where the output will be written
; outfile: IDL variable containing the name of the file containing the list of detected source
;
;

;  ATTENZIONE AL PSFPIX!!!!!!!!!!!!!!!!!!!
; 
;psfpix = 3.  ;this assumes that the image is such that the PSF FWHM is covered by three pixels. it is needed for the sanity check of the source ellipse guess which is done further down
; 
;psfpix = 1.56 ; for PACS Blue
;psfpix = 2.7 ; for PACS Red
;psfpix = 5.6 ; for MIPSGAL24
; 
;Default is 3 pixel if keyword is not setted.
;
;
;	USED Functions :im_deriv.pro		-	Compute image derivatives
;					im_threshold.pro	-	Compute Mask map given the Threshold
;					deriv_5.pro		-	5-points Derivate function  - along x and y axis
;					deriv_45.pro		-	5-points Derivate function  - along diagonals
;					remove_regions.pro	- 	Remove pixels group less than NPIXEL
;
; 	KEYWORDS :		PSFPIX			-	Property of the map. Define the number of pixels that sample the instrumental PSF.
;					NPIXMASK		-	Parameter selecting the minimum number of closest-neighbours above the threshold to be found to define a source candidate.
;					ALLOW_SINGLE		- 	Allow single pixels above the thresholds to be considered as source center candidates
;					SMOOTHING		-	Activate internal smoothing of the image usign a boxcar. The width can be setted and has to be an odd number.
;					NO_OVERWRITE	-	If Setted it will check if the derivate images are already computed. If they are not computed the code compute them, otherwise simply read the images.
;					ALL_NEIGHBOURS	- 	Consider pixels along diagonals while checking closest-neighbours. (Default no set)
;					DERIVATE		- 	Set this to have the standard 3-points derivative. (Default not set 5-points derivate)
;					THRESH			- 	Define the criteria to detect pixels as source center candidates. (Default not set)
;					ABSCURV			- 	Convert input threshold level as absolute curvature value
;					RANGE 			-	Number of pixels away from the center where to check second derivative minima
; SUPER_RESOLUTION is a keyord to resolve sources in curvature pixel clusters: if it is set then each cluster pixel is checked with respecto to its neighbours considering ewach derivative direction separately, otherwise the check is done using the average derivative

function 	detection,dir,a1,nsigma,outdir,outfile, $
		smoothing=smoothing,npixmask=npixmask,psfpix=psfpix,derivate=derivate, $
		no_overwrite=no_overwrite, allow_single=allow_single, all_neighbours=all_neighbours, $
		thresh=thresh, interactive=interactive, range=range, super_resolution=super_resolution, $
		abscurv=abscurv, local_thresh=local_thresh, fact_mask=fact_mask, checkhits=checkhits

;timer, /START
;_________________________________________________________
; Initial settings
;_________________________________________________________

COMMON DERIV, xd2, yd2, x45d2, y45d2
COMMON DERIVTHRESH, xd2m, yd2m, x45d2m, y45d2m

border=2L
if NOT keyword_set(range) then range = 8 else range=range	; Number of pixels away from the center where to check second derivative minima				

if (keyword_set(super_resolution)) then superres_key=',/super_resolution' else superres_key=''

nsigma=float(nsigma)
stsig=pad_parameter(nsigma,'0',5)

; this assumes that the image is such that the PSF FWHM is covered by
; three pixels. it is needed for the sanity check of the source
; ellipse guess which is done further down 

if NOT keyword_set(psfpix) then psfpix = 3. else psfpix = psfpix

if (keyword_set(npixmask) eq 0) then npixmask=4
if (keyword_set(allow_single)) then npixmask=1 
print, "Using assumption that PSF on image is sampled by", psfpix, " pixels"
print, "Using setup for source detection of ", npixmask, " neighbour pixels"

;_________________________________________________________
; Reading the image
;_________________________________________________________

print, 'Reading the Input Image'
a=readfits(dir+a1,ha1,/silent)

if keyword_set(CHECKHITS) then begin
  frac_hits = 0.6
  dbox = 5
  knownp2a = [3.2, 4.5, 6.0, 8.0, 11.5]
  pix2asec=abs(sxpar(ha1,'CDELT1'))*3600.
  indxband = where(ABS(knownp2a - pix2asec) lt 1E-1)
  knownband=['blue','red','PSW','PMW','PLW']
  hitfiles=file_search(dir+'/hits*'+knownband(indxband)+'*.fits')
;  ahit = readfits(dir+checkhits, /SILENT)
  ahit = readfits(dir+'/'+hitfiles(0), /SILENT)
  ahit = smooth(ahit,dbox)
  okpix = where(ahit gt frac_hits*max(ahit), complement=excludepix,ncomplement=nexcludepix)
  if (nexcludepix gt 0) then a(excludepix) = 0.
endif

extast, ha1, astr
print, 'Checking the Map Coordinate System'

if ((astr.ctype[0] eq 'GLON-TAN') and (astr.ctype[1]  eq 'GLAT-TAN')) or ((astr.ctype[0] eq 'GLON-CAR') and (astr.ctype[1]  eq 'GLAT-CAR')) then begin

	print, "Map has Galactic Coordinates"
	unitcoord = 'galactic'

endif else begin
	if (astr.ctype[0] eq 'RA---TAN') and (astr.ctype[1]  eq 'DEC--TAN') then begin
		print, "Map has Equatorial Coordinates"
		unitcoord = 'fk5'
	endif else begin
		print, "Map Coordinates not Recognize - There could be an issue with region files in wcs system'
		unitcoord = 'wcs'
	endelse	
endelse	

if (keyword_set(smoothing) eq 1) then begin
  print, "Smoothing Keyword active: Using a smoothing length = ", smoothing
  a=smooth(a,smoothing,/NAN,/edge_truncate)
endif

;_________________________________________________________
; Computing Image derivatives
;_________________________________________________________
if keyword_set(no_overwrite) eq 1 then  begin
	
	file = outdir+'/'+'allder2_'+a1
	print, "Checking if derivative images are already computed" 
	dd = file_search(file,count=count)
	
	if KEYWORD_SET(local_thresh) then begin 
		
		print, "Checking if local threshold images are already computed"
		dd1 = file_search(outdir+'/'+'*_'+strmid(a1,0,strpos(a1,'.fits'))+'_median.fits',count=count1) 
		if (count1 eq 4) then begin
			print, 'Found four thresholding images - Not recomputing them'
			local_thresh_comp = 0
		endif else begin
			print, 'Not found all the thresholding images - Computing'
			local_thresh_comp = local_tresh
		endelse		
		
	endif
		
	if (count le 0) then begin 
		print, "No Derivate image found"	
		ders=strmid(string(a),10,3)
		seln=where(ders eq 'NaN' or ders eq 'nan',nseln)
		if (nseln ne 0) then a(seln)=-1000.

		if keyword_set(smoothing) then begin
		 	if keyword_set(derivate) then begin
				dd = im_deriv(a, outdir, a1, ha1, smoothing=smoothing, derivate=derivate, local_thresh=local_thresh_comp) 
			endif else dd = im_deriv(a, outdir, a1, ha1, smoothing=smoothing, local_thresh=local_thresh_comp)
		endif else begin
			if keyword_set(derivate) then dd = im_deriv(a, outdir, a1, ha1, derivate=derivate, local_thresh=local_thresh_comp) else dd = im_deriv(a, outdir, a1, ha1, local_thresh=local_thresh_comp)
		endelse
	endif

endif else begin

	if KEYWORD_SET(local_thresh) then begin 
		
		print, "Checking if local threshold images are already computed"
		dd1 = file_search(outdir+'/'+'*_'+strmid(a1,0,strpos(a1,'.fits'))+'_median.fits',count=count1) 
		if (count1 eq 4) then begin
			print, 'Found four thresholding images - Not recomputing them'
			local_thresh_comp = 0
		endif else begin
			print, 'Not found all the thresholding images - Computing'
			local_thresh_comp = local_thresh
		endelse		
		
	endif else local_thresh_comp = 0.

	ders=strmid(string(a),10,3)
	seln=where(ders eq 'NaN' or ders eq 'nan',nseln)
	if (nseln ne 0) then a(seln)=-1000.
		
	if keyword_set(smoothing) then begin
		if keyword_set(derivate) then begin
			dd = im_deriv(a, outdir, a1, ha1, smoothing=smoothing, derivate=derivate, local_thresh=local_thresh_comp)
		endif else dd = im_deriv(a, outdir, a1, ha1, smoothing=smoothing, local_thresh=local_thresh_comp) 
	endif else begin
		if keyword_set(derivate) then dd = im_deriv(a, outdir, a1, ha1, derivate=derivate, local_thresh=local_thresh_comp) else dd = im_deriv(a, outdir, a1, ha1, local_thresh=local_thresh_comp)
	endelse
	
endelse

xd2 = readfits(outdir+'/'+'der2x_'+a1,ha1,/silent)
yd2 = readfits(outdir+'/'+'der2y_'+a1,ha1,/silent)
x45d2 = readfits(outdir+'/'+'der2x45_'+a1,ha1,/silent)
y45d2 = readfits(outdir+'/'+'der2y45_'+a1,ha1,/silent)
der2=(xd2+yd2+x45d2+y45d2)/4.

sz = size(der2)

n1 = sz(2)
n2 = sz(1)

;n1=n_elements(der2(0,*))
;n2=n_elements(der2(*,0))

;__________________________________________________
; Statistic on image derivates and create Mask file
;__________________________________________________

if NOT keyword_set(local_thresh) then local_thresh = 0

if NOT keyword_SET(ABSCURV) then begin
	if not keyword_set(LOCAL_THRESH) then begin
				
		print,'N sigma Threshold = ', stsig
 		mask = im_threshold(der2, nsigma, xd2, yd2, x45d2, y45d2) 

		sdev = mask.thresh/nsigma
	
		print,'Standard Deviation of Second Derivative image = ',sdev
		print,'You have chosen a threshold of ',mask.thresh, ' corresponding to ',nsigma,' sigma' 

	endif else begin

		print, 'You have chosen to compute local thresholding'
		print,'N sigma Threshold = ', stsig
		 
		xd2m = readfits(outdir+'/'+'der2x_'+strmid(a1,0,strpos(a1,'.fits'))+'_median.fits',ha1m,/silent)
		yd2m = readfits(outdir+'/'+'der2y_'+strmid(a1,0,strpos(a1,'.fits'))+'_median.fits',ha1m,/silent)
		x45d2m = readfits(outdir+'/'+'der2x45_'+strmid(a1,0,strpos(a1,'.fits'))+'_median.fits',ha1m,/silent)
		y45d2m = readfits(outdir+'/'+'der2y45_'+strmid(a1,0,strpos(a1,'.fits'))+'_median.fits',ha1m,/silent)
		
		if local_thresh lt 10 then begin
			
			window = 30
			print, 'Adopting default size to evaluate the local threshold'
		endif else begin
			window = local_thresh
		endelse
					
		print, 'Adopting the local thresholding computed in windows of size ', window, ' pixels' 
		
		mask = im_local_thresh(der2, nsigma)
	endelse

endif else begin
	print, "Threshold defined in absolute curvature value"
	print, "Threshold = ", nsigma
	mask = im_threshold(der2, nsigma, xd2, yd2, x45d2, y45d2, /ABSCURV) 
endelse

hamask = ha1
sxaddpar, hamask, 'TRESH', mask.thresh
sxaddpar, hamask, 'NPIXMASK', npixmask
if keyword_SET(SMOOTHING) then sxaddpar, hamask,'SMOOTH', smoothing
if keyword_SET(ABSCURV) then sxaddpar, hamask,'ABSCURV', abscurv

writefits,outdir+'/'+'mask_'+stsig+'_'+a1,mask.mask,hamask
	

print, 'Search for pixels above threshold'
mas1=where(mask.mask eq 10000,n)
if (n le 1) then return,-1  ;at least two pixels are needed otherwise the grouping will fail
print,'Found ',n,' pixels above the threshold'
print,'Removing Pixel Groups smaller than ', NPIXMASK,' pixels'
cut_ = npixmask - 1			; Size of the Clumps to be removed 

;********** Code to remove single pixels

if not keyword_set(ALLOW_SINGLE) then begin

	print, 'Pre-Filtering: Removing lonely pixels from the mask'
	mask_in=mask.mask
	if not keyword_set(ALL_NEIGHBOURS) then neigh_single,mask_in,mask_out else neigh_single,mask_in,mask_out, /ALL_NEIGHBOURS
	print,'Remaining pixels above threshold after pre-filtering', n_elements(where(mask_out))
	mask.mask=mask_out

endif


if KEYWORD_SET(all_neighbours) then  mas = remove_regions(mask.mask,cut= cut_, /ALL_NEIGHBOURS) else mas = remove_regions(mask.mask,cut= cut_)	; Remove all the Clumps with size smaller than NPIXMASK
writefits,outdir+'/'+'mask_'+stsig+'_'+strmid(a1,0,strpos(a1,'.fit'))+'_removed.fits', mas, hamask

mas1 = where(mas eq 1., n)
print,'Found ', n, ' pixels in regions wide less than ', npixmask, ' pixels' 

;____________________________________________________
; Group Pixels to detect Sources
;____________________________________________________

source=0
if keyword_set(ALL_NEIGHBOURS) then begin
	if keyword_set(thresh) then z=execute('source= find_sources(mas,a,xd2,yd2,x45d2,y45d2,der2, nsigma, thresh=thresh /ALL_NEIGHBOURS'+superres_key+')') else z=execute('source = find_sources(mas,a,xd2,yd2,x45d2,y45d2,der2, nsigma,/ALL_NEIGHBOUR'+superres_key+')')
endif else begin
	if keyword_set(thresh) then z=execute('source = find_sources(mas,a,xd2,yd2,x45d2,y45d2,der2, nsigma, thresh=thresh'+superres_key+')') else z=execute('source = find_sources(mas, a,xd2,yd2,x45d2,y45d2,der2, nsigma'+superres_key+')')
endelse
	
		; Find Centers of detected sources. Check in the single pixel group if there are

if (source(0,0) eq -1) then begin
  print,'No valid clusters of curvature pixels found'
  return,0
endif

ks = n_elements(source(0,*)) 

;______________________________________________________
; Estimate source sizes from the second derivative maps
;______________________________________________________

print, 'Estimates initial guess for Gauss fitting'

openw,unit1,outdir+'/sources_der2ellipses_'+stsig+'_'+strmid(a1,0,strpos(a1,'.fits'))+'.reg',/get_lun
printf,unit1,'# File produced by detection.pro'
printf,unit1,'# field :  '+a1
printf,unit1,'# Coordinates of points for initial FWHM guess'
printf,unit1,'global color=green dashlist=8 3 width=1 font="helvetica 10 normal" select=1 highlite=1 dash=0 fixed=0 edit=1 move=1 delete=1 include=1 source=1'
printf,unit1,'physical'
st='point('
st1=') # point=box'

source_size=fltarr(4,ks)

; Vector with fitted ellipse major and minor axis, the position angle and a flag to tell the gauss fitting program 
; if the ellipse properties are to be kept fixed =1 or free =0)

source_ellipse=fltarr(4,ks) ; 

openw,unit20, outdir+'ellipse_axis.dat',/get_lun

;der2_ = [yd2, x45d2, xd2, y45d2]

der2_ = dblarr(n2,n1, 4)
der2_(*,*,0) = yd2
der2_(*,*,1) = x45d2
der2_(*,*,2) = xd2
der2_(*,*,3) = y45d2

dir_ = ['X','XY','Y','YX']
indx_ = [4,2,0,6]

;defin OBJ ROI for ellipse region of interests
;roi_total=obj_new('IDLanROIGroup')

source_mask=a & source_mask(*,*)=0.

for sou=0,ks-1 do begin
  	ell_xpoi=fltarr(8)
  	ell_ypoi=fltarr(8)
  	radii=fltarr(8)  ; Hold the distance of opposite points in the four directions
  	use_points=intarr(8) & use_points(*)=0
	
	; Do not evaluate the size for sources near the borders
	
  	if (source(0,sou) lt range+1 or source(1,sou) lt range+1 or source(0,sou) gt n_elements(der2(*,0))-(range+1) or source(1,sou) gt n_elements(der2(0,*))-(range+1)) then begin
;    		source_size(*,sou)=0
		bordersource=1
  	endif else begin
		bordersource=0
	endelse
	
	if (bordersource eq 0) then begin
		for jj = 0,3 do begin
			
			sou_ = sou_size(der2_(*,*,jj), source(0,sou), source(1,sou), direction=dir_(jj),range=range)
			source_size(jj,sou) = sou_.dist

			radii(indx_(jj)) = sou_.radii(0)
			radii(indx_(jj)+1) = sou_.radii(1)
			ell_xpoi(indx_(jj)) = sou_.ellpos(0,0)
			ell_xpoi(indx_(jj)+1) = sou_.ellpos(1,0)
			ell_ypoi(indx_(jj)) = sou_.ellpos(0,1)
			ell_ypoi(indx_(jj)+1) = sou_.ellpos(1,1)
		
		endfor
		
			
; _____________________________________________________________________________		
; _____________________________________________________________________________		

;
; CREATE FILE WITH RADII IN DIFFERENT DIRECTIONS
;
    	printf,unit20,sou+1,radii
	
	
	; ____________________________________________________
	; Check points to be not considered in ellipse fitting 
    	; ____________________________________________________

;		mom=moment(radii,sdev=sig_size)
;    		qmom=where(abs(radii-mom(0)) le 1.*sig_size)
;
;    		colpoi=strarr(8)
;    		colpoi(*)='red'
;    		colpoi(qmom)='green'
;
;    		for iii=0,n_elements(qmom)-1 do use_points(qmom(iii))=1		; Select only points whose distances do not discard excessively from source center

        dist_paragone=fltarr(8)
        for tt=0,7,2 do begin
;          dist_paragone(tt)=((radii(tt)+radii(tt+1))/2.)
;          dist_paragone(tt+1)=dist_paragone(tt)
		
		radialdistance = [radii(tt),radii(tt+1)]
          dist_paragone(tt)=min(radialdistance)
	  check_dist = dist_paragone(tt)
	  
	  if dist_paragone(tt) le psfpix/2. then begin
	  	indx_temp = where(radialdistance ne check_dist, nindx_temp)
		if nindx_temp ne 0 then dist_paragone(tt) = radialdistance(indx_temp(0))
	  endif 
          dist_paragone(tt+1)=dist_paragone(tt)
        endfor
          
        colpoi=strarr(8)
 		colpoi(*)='red'
        for tt=0,7 do begin
          if (abs(radii(tt)-dist_paragone(tt))/dist_paragone(tt) le 0.2) then begin
            use_points(tt)=1
    		colpoi(tt)='green'
          endif
        endfor

	;________________________________________________________________________________________________________________
	; NEW!!! NEW!!! Check if more contiguous points are marked as not used if so replace their distance with the mean 
	;
	
	arrorder = [0,2,4,6,1,3,5,7]
	check_use_points = use_points(arrorder)		; Resort the array to have the points ordered in PA 
	
	check_use_points_ext = [use_points(7),check_use_points,use_points(0)]	; Add the other point before PA = 0 and after PA 335
	dummy_check_use_points = check_use_points_ext
	
	indx_check = where(check_use_points_ext eq 0, nremove)	; Check if there are points that should not be used
	
	if nremove gt 0 then begin
	
		for nnrem = 0, nremove-1 do begin
		
		if indx_check(nnrem) ne 0 and indx_check(nnrem) ne 9 then begin	; We do not want to check the multiple points added for continuity at PA = -45 and PA = 405
			
			if check_use_points_ext(indx_check(nnrem) - 1) eq 0 and check_use_points_ext(indx_check(nnrem) + 1) eq 0 then begin	; Check if neighbour points are active or not
				
				dummy_check_use_points(indx_check(nnrem)) = 1
				
				if indx_check(nnrem) lt 5 then begin
					tt = 2*(indx_check(nnrem) -1)
			;		dist_paragone(tt) = (radii(tt)+radii(tt+1)/2.)
					colpoi(tt) = 'green'
				endif else begin
					
					tt = 2*(indx_check(nnrem) -1 - 4) +1
					colpoi(tt) = 'green'
					
				endelse	
			endif
		endif	
		
		endfor
		
	endif
	
	dummy = dummy_check_use_points[1:8]
	arrorder = [0,4,1,5,2,6,3,7]
	use_points = dummy(arrorder)

; TEMP METHOD
;	if nremove gt 0 then begin
;		
;		indx_p = indx + 1 
;		check_indx_p = where(indx_p eq 8, ncheck)
;		if ncheck gt 0 then indx_p(where(indx_p eq -1)) = 0
;
;		indx_m = indx - 1
;		
;		check_indx_m = where(indx_m eq .1, ncheck)
;		if ncheck gt 0 then indx_m(where(indx_m eq -1)) = 7
;		
;	
;	endif
		
	; ____________________________________________________
	; Fit the Ellipse  
    	; ____________________________________________________

    	ell_fac=2./1.47  
	
	;  Ellipse fitting routine returns the semi-axis
	;  Factor of 1.47 is due to the the difference between the flexus (where the second derivative has its maximum -or minimum in the way we do it here)
	;  and the width of half maximum

    	distarr = [source_size(0,sou), source_size(1,sou), source_size(2,sou), source_size(3,sou)]
    	paarr=[0.,45.,90.,135.]/180.*!pi
	
    	qdinimax=where(distarr eq max(distarr))
    	qdinimin=where(distarr eq min(distarr))
    	
		start_par=[distarr(qdinimin)/2.,distarr(qdinimax)/2.,source(0,sou),source(1,sou),paarr(qdinimax)] ; Starting parameters: Semiaxis Minor, Semiaxis Major, Center x0, center 	y0, Position Angle minor axis

	; Save the points for the ellipse fitting
	          
    	for kp1=0,7 do printf,unit1,st,strcompress(string(ell_xpoi(kp1)+1),/remove_all),',',strcompress(string(ell_ypoi(kp1)+1),/remove_all),st1,' color=',colpoi(kp1)
    	printf,unit1,'# text('+strcompress(string(source(0,sou)+1),/remove_all)+','+strcompress(string(source(1,sou)+1),/remove_all)+' text={'+strcompress(string(fix(sou)+1),/remove_all)+'}'

;________________________________________________________________________________
; Identify the Region of Interest to fit the ellipse from Second Derivative Image
;________________________________________________________________________________

    	subim=der2(source(0,sou)-range:source(0,sou)+range,source(1,sou)-range:source(1,sou)+range)
    	subim_mask=subim & subim_mask(*,*)=0.
    	qusepoints=where(use_points eq 1)

	; Build Mask of pixels inside the polygon identified by the 8 points of the ellipse	
    	for i1=-range,range do begin
      		for j1=-range,range do begin
        		if (inside(i1+range,j1+range,ell_xpoi(qusepoints)-source(0,sou)+range,ell_ypoi(qusepoints)-source(1,sou)+range) eq 1) then subim_mask(i1+range,j1+range)=1.
      		endfor
   	endfor
    	
    	roi_index=where(subim_mask eq 1,nindex)
	
	; Fitting the Ellipse region with FIT_ELLIPSE procedure
	
    	if (nindex gt 2) then begin
      		fitell=fit_ellipse(roi_index,xsize=2.*range+1,ysize=2.*range+1,center=ellc,orientation=ello,semiaxes=ells)
    	
		; this constant value has to be subtracted off the fitted ellipse SEMIaxes because with the RoI ellipse fitting the fitted ellipse is always bigger 
		; than the area delimitated by the 8 points. it seems that subtracting two pixels brings the ellipse axes (and so subtracting 1 form each semi-axis) 
		; to more reasonable values...VERY EMPIRICAL
   		
			ax_corr=0.5  

      		source_ellipse(0,sou)=(ells(0)-ax_corr)*ell_fac  
      		source_ellipse(1,sou)=(ells(1)-ax_corr)*ell_fac
      		source_ellipse(2,sou)=ello/180.*!pi   ;angle is in radians 
   	        source_ellipse(3,sou)=1
	; Region Files with the ellipses fitted on the negative minima of the second derivative
	; Not the rescaled FWHM
			printf,unit1,'ellipse('+strcompress(string(source(0,sou)+1),/remove_all)+','+strcompress(string(source(1,sou)+1),/remove_all)+','+strcompress(string(ells(0)-ax_corr),/remove_all)+','+strcompress(string(ells(1)-ax_corr),/  remove_all)+','+strcompress(string(ello mod 360.),/remove_all)+')'
  
	; Safety Check - If the detected source is too big, more than 3 times the PSF, or too small, less than the PSF, 
	; it is assumed as guess a sligthly elongated ellipse.
	
      		if (source_ellipse(0,sou) gt 3.*psfpix or source_ellipse(1,sou) gt 3.*psfpix) then begin
        		source_ellipse(0,sou)=1.*psfpix
        		source_ellipse(1,sou)=1.1*psfpix
        		source_ellipse(2,sou)=0.
        		source_ellipse(3,sou)=0 ;if the estimated ellipse is greater than 3 times the PSF then the estimate is likely to be wrong so that the flag is set to 0 to leave it free in gaussian fitting
      		endif
      		if (source_ellipse(0,sou) lt psfpix) then begin
        		source_ellipse(0,sou)=1.*psfpix
			source_ellipse(3,sou)=-1.			
      		endif
      		if (source_ellipse(1,sou) lt psfpix) then begin
        		source_ellipse(1,sou)=1.*psfpix
        		source_ellipse(3,sou)=-1. 
      		endif
      	endif else begin
      		source_ellipse(0,sou)=1.*psfpix
      		source_ellipse(1,sou)=1.*psfpix
      		source_ellipse(2,sou)=0.
      		source_ellipse(3,sou)=0.
      	endelse
      	   
	        ; create final ellipse ROIs for source mask creation to be given to PHOTOMETRY; use ellipse masks twice the FWHM to exclude also tails of sources
   		x_vert=fltarr(8) & y_vert=fltarr(8)

		if not keyword_set(fact_mask) then fact_mask = 2


   		for vert=0,7 do begin
			x_vert(vert)=source(0,sou)+(cos(source_ellipse(2,sou))*source_ellipse(0,sou)/2.*fact_mask*cos(vert*!pi/4.))-(sin(source_ellipse(2,sou))*source_ellipse(1,sou)/2.*fact_mask*sin(vert*!pi/4.))
  			y_vert(vert)=source(1,sou)+(sin(source_ellipse(2,sou))*source_ellipse(0,sou)/2.*fact_mask*cos(vert*!pi/4.))+(cos(source_ellipse(2,sou))*source_ellipse(1,sou)/2.*fact_mask*sin(vert*!pi/4.))
		endfor
		
		
		roi=obj_new('IDLanROI',x_vert,y_vert)
		tmp_mask=roi->ComputeMask(dimensions=[sxpar(ha1,'NAXIS1'),sxpar(ha1,'NAXIS2')])
           	tmp_mask=tmp_mask/255.*(sou+1)  ;put mask value equal to source ID number
		source_mask=source_mask+tmp_mask
		qsum=where(source_mask gt sou+1,nqsum)
		if (nqsum gt 0) then source_mask(qsum)=sou+1
		obj_destroy,roi
;;;;;;;;;;;;;;;		
      			
		endif else begin
      		
		print,'Source ',sou,' is too close to image border...'
      		source_size(*,sou)=0
    	endelse
	
    
endfor

close,unit1
close,unit20
free_lun,unit1
free_lun,unit20

; writes the sources mask image form the ellipse RoI
writefits,outdir+strmid(a1,0,strpos(a1,'.fits'))+'_sourcesmask.fits',source_mask,ha1

; Build up of strings of RA and DEC in sexagesimal units (hh:mm:ss) (dd:mm:ss).

ra=dblarr(n_elements(source(0,*)))
dec=dblarr(n_elements(source(0,*)))
for jj=0L,n_elements(source(0,*))-1 do begin
  xyad,ha1,reform(source(0,jj)),reform(source(1,jj)),ra0,dec0,/celestial
  ra(jj)=ra0
  dec(jj)=dec0
endfor

ras=strarr(n_elements(ra))
decs=strarr(n_elements(ra))


for ij=0L,n_elements(ra)-1 do begin

  ra1=fix(ra(ij)/15.)
  ra2=fix((ra(ij)/15.-ra1)*60.)
  ra3=(((ra(ij)/15.-ra1)*60.)-ra2)*60.
  if (dec(ij) ge 0.) then segno='+' else segno='-'
  dec1=fix((dec(ij)))
  dec2=fix(abs((dec(ij)-dec1)*60.))
  dec3=abs(((abs(dec(ij)-dec1)*60.)-dec2)*60.)
  r3=strmid(string(ra3),7,5)
  d3=strmid(string(dec3),7,5)
  if (strmid(r3,0,1) eq '.' ) then r3='00'+strmid(r3,0,3)
  if (strmid(d3,0,1) eq '.' ) then d3='00'+strmid(d3,0,3)
  if (strmid(r3,1,1) eq '.' ) then r3='0'+strmid(r3,0,4)
  if (strmid(d3,1,1) eq '.' ) then d3='0'+strmid(d3,0,4)
  r2=strmid(string(ra2),6,2)
  d2=strmid(string(dec2),6,2)
  if (strmid(r2,0,1) eq ' ') then r2='0'+strmid(r2,1,1) else r2=r2
  if (strmid(d2,0,1) eq ' ') then d2='0'+strmid(d2,1,1) else d2=d2
  decs(ij)=strmid(string(dec1),5,3)+':'+d2+':'+d3
  ras(ij)=strmid(string(ra1),5,3)+':'+r2+':'+r3
  
endfor

; __________________________________________
; Save Detection Files
; __________________________________________

print,' '
print,'Writes output file (detection catalogue)'

outfile='sources_'+stsig+'_'+strmid(a1,0,strpos(a1,'.fits'))+'.dat'

openw,unit,outdir+'/'+outfile,/get_lun
printf,unit,'# File produced by detection.pro'
printf,unit,'# field :  '+a1
printf,unit,'# Coordinates of detected sources'
printf,unit,'# '
printf,unit,'# sourceID      X      Y     Xaxis    Yaxis    PA   FitFlag   RA        DEC           RA            DEC   ';       Back       Rms  '
printf,unit,'#              pxl    pxl   pxl     pxl     Rad            Deg        Deg         h:m:s          d:m:s  ';     MJy/sr    MJy/sr'
printf,unit,'# ============================================================================';======================='
for kp=0L,n_elements(source(0,*))-1 do printf,unit,format='(2x,i5,2(2x,f10.3),1x,4(2x,f6.1),3x,f10.6,2x,f10.6,2x,a12,2x,a12,2x,f7.2,2x,f7.2)',kp+1,source(0,kp)+1,source(1,kp)+1,source_ellipse(0,kp),source_ellipse(1,kp),source_ellipse(2,kp),source_ellipse(3,kp),ra(kp),dec(kp),ras(kp),decs(kp)

close,unit
free_lun,unit


; __________________________________________
; Save Region files for detected sources
; __________________________________________

if unitcoord eq 'fk5' then begin

	coord = [transpose(ras),transpose(decs)]

endif else begin
	
	if unitcoord eq 'galactic' then begin
		  
		  lll=dblarr(n_elements(source(0,*)))
		  bbb=dblarr(n_elements(source(1,*)))

		  	
		  for jj = 0,n_elements(source(0,*))-1 do begin
		  	xyad,ha1,reform(source(0,jj)),reform(source(1,jj)),l0,b0,/galactic
			lll(jj)=l0
			bbb(jj)=b0
		  endfor
		  
  		  if n_elements(lll) gt 1 then begin 
		   
			  coord = [transpose(STRCOMPRESS(string(lll, FORMAT='(F15.6)'),/REMOVE_ALL)), transpose(STRCOMPRESS(string(bbb, FORMAT='(F15.6)'),/REMOVE_ALL))]
		   
		  endif else  coord = [STRCOMPRESS(string(lll, FORMAT='(F15.6)'),/REMOVE_ALL),STRCOMPRESS(string(bbb, FORMAT='(F15.6)'),/REMOVE_ALL)]

	endif

endelse

save_ = save_reg(source, source_ellipse, 'blue', a1, outdir, stsig)
save_ = save_reg(source, source_ellipse, 'red', a1, outdir, stsig, coord_system=coord,unitcoord=unitcoord)

print,n_elements(source(0,*)),' sources found'
print,' '

save, outfile, filename='detection.sav'
;timer, /STOP, /PRINT
return,n_elements(source(0,*))

end
