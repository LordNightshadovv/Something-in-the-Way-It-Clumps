; Function RES_PHOTO
; 
; 	Using to subtract the fitted source from the ima and compute the RMS
;
;
;	SDEV1:	Standard Deviation Residuals after source subtraction and then fit of a planar background on pixels not belonging to the other sources.
;	SDEV3:	Standard Deviation Residuals after source subtraction and then fit of a planar background on pixels not belonging to any source.
;	SDEV2:	Standard Deviation Residuals after fit subtraction on pixels not belonging to the other sources in the subfield.
;	SDEV4:	Standard Deviation Residuals after fit subtraction on pixels not belonging to any source in the subfield.

function res_photo, im,dmax, windowcenter, f0, center_fit_x0, center_fit_y0, xsigma, ysigma, pa, yfit, fact=fact, multiple=multiple, eachsour=eachsour, mask=mask

minpix = 4	; MINIMUM NUMBER OF PIXELS TO MAKE THE STATISTIC

if keyword_set(fact) then fact = fact else fact = 1.
	
  xwin1=max([nearint(windowcenter(0)) - fact*dmax(0),1])
  xwin2=min([nearint(windowcenter(0)) + fact*dmax(0),n_elements(im(*,0))-1])
  ywin1=max([nearint(windowcenter(1)) - fact*dmax(1),1])
  ywin2=min([nearint(windowcenter(1)) + fact*dmax(1),n_elements(im(0,*))-1])

  
  
  im1 = im(xwin1:xwin2,ywin1:ywin2)
  sources = im1 
  sources(*,*) = 0.

  if NOT keyword_set(multiple) then begin 
; 	  x0 = center_fit_x0  - windowcenter(0) + fact*dmax(0)
;	  y0 = center_fit_y0  - windowcenter(1) + fact*dmax(1)
 	  x0 = center_fit_x0  - xwin1
	  y0 = center_fit_y0  - ywin1
	
	  gaussian = make_gauss(im1, f0, x0, y0, xsigma, ysigma, pa)
	  sources = gaussian
  
  endif else begin
  
  for j = 0, n_elements(center_fit_x0)-1 do begin

 ; 	     	       	x0 = center_fit_x0(j) - windowcenter(0,min(ii)) + fact*dmax(0,min(ii))
 ;       	       	y0 = center_fit_y0(j) - windowcenter(1,min(ii)) + fact*dmax(1,min(ii))
		 	  x0 = center_fit_x0(j)  - xwin1
			  y0 = center_fit_y0(j)  - ywin1

        	       	gaussian = make_gauss(im1, f0(j), x0, y0, xsigma(j), ysigma(j), pa(j))
        	       	sources = sources + gaussian
  endfor

 ENDELSE  
 
 if keyword_set(eachsour) then begin
	
	xwin1_ = max([nearint(windowcenter(0)) - eachsour(0) - xwin1,0])
	xwin2_ = min([nearint(windowcenter(0)) + eachsour(0) - xwin1,n_elements(im1(*,0))-1])
	ywin1_ = max([nearint(windowcenter(1)) - eachsour(1) - ywin1,0])
	ywin2_ = min([nearint(windowcenter(1)) + eachsour(1) - ywin1,n_elements(im1(0,*))-1])
	
	;print, " WIN SIZE EACH SOUR", xwin1_, xwin2_, ywin1_, ywin2_
	
 endif else begin
 	xwin1_ = 0
	xwin2_ = n_elements(im1(*,0))-1
	ywin1_ = 0
	ywin2_ = n_elements(im1(0,*))-1
 	;print, " WIN SIZE", xwin1_, xwin2_, ywin1_, ywin2_

 endelse
 
 
  resid1 = im1 - sources
  pl = mpfit_plane(resid1,/QUIET)
  
  residual_image = resid1 - pl.plane
  
  subresidual_image = residual_image(xwin1_:xwin2_,ywin1_:ywin2_)
  
  if keyword_set(mask) then begin
  	
	newmask = mask.mask(xwin1_:xwin2_,ywin1_:ywin2_)
	newmask_back = mask.maskbck(xwin1_:xwin2_,ywin1_:ywin2_)
  	
	indx = where(newmask eq 1E5,complement=iindx, ncomplement=niindx)	
	indx_back = where(newmask_back eq 1E5,complement=iindx_back, ncomplement=niindx_back)	
	mom_ = moment(subresidual_image(iindx) , sdev=sdev1)
	if niindx gt minpix then mom_ = moment(subresidual_image(iindx) , sdev=sdev1) else sdev1 = !VALUES.F_NAN
	if niindx_back gt minpix then mom_ = moment(subresidual_image(iindx_back), sdev=sdev3) else sdev3 = !VALUES.F_NAN
		
  endif else	mom_ = moment(subresidual_image , sdev=sdev1)
 
  
  resid2 = im1 - yfit
  subresidual_image_fit = resid2(xwin1_:xwin2_,ywin1_:ywin2_)
  
  if keyword_set(mask) then begin

	newmask = mask.mask(xwin1_:xwin2_,ywin1_:ywin2_)
  	newmask_back = mask.maskbck(xwin1_:xwin2_,ywin1_:ywin2_)
	
	indx = where(newmask eq 1E5,complement=iindx, ncomplement=niindx)	
	indx_back = where(newmask_back eq 1E5,complement=iindx_back, ncomplement=niindx_back)	
	mom_ = moment(subresidual_image_fit(iindx) , sdev=sdev2)
	if niindx gt minpix then mom_ = moment(subresidual_image_fit(iindx) , sdev=sdev2) else sdev2 = !VALUES.F_NAN
	if niindx_back gt minpix then mom_ = moment(subresidual_image_fit(iindx_back), sdev=sdev4) else sdev4 = !VALUES.F_NAN
		
	
  endif else	mom_ = moment(subresidual_image_fit , sdev=sdev2)
   
; DEBUGGING PURPOSE

; window, 1, xpos=0, ypos=500, xs=400, ys=400, title='Subframe'
; surface, im1
 z_range = !z.crange
; window, 2, xpos=400, ypos=500, xs=400, ys=400, title='Sources'
; surface, sources
; window, 3, xpos=800, ypos=500, xs=400, ys=400, title='Residual'
; surface, residual_image
; window,4, xpos=000, ypos=0, xs=400, ys=400 , title='Fit'
; surface, yfit
; window,5, xpos=400, ypos=0, xs=400, ys=400 , title='Residual 2' 
; surface, subresidual_image_fit, ZR=z_range
; window,5, xpos=400, ypos=0, xs=400, ys=400 , title='Residual 2 MASK' 
 if n_elements(indx) gt 1 then subresidual_image_fit(indx) = !VALUES.F_NAN
; surface, subresidual_image_fit, ZR=z_range 

; window,6, xpos=800, ypos=0, xs=400, ys=400 , title='Residual 2 MASK BCK' 
 if n_elements(indx) gt 1 then subresidual_image_fit(indx_back) = !VALUES.F_NAN
; surface, subresidual_image_fit, ZR=z_range 
 
 
;print, "STANDARD DEVIATIONS ", sdev1, sdev2, sdev3, sdev4
;stop
 return, {sdev1:sdev1, sdev2:sdev2, sdev3:sdev3,sdev4:sdev4}
 end
  
  
