function find_sources, mas, a,der2, nsigma, all_neighbours=all_neighbours, thresh = thresh, super_resolution = super_resolution, local_thresh=local_thresh

COMMON DERIV, xd2, yd2, x45d2, y45d2
COMMON DERIVTHRESH, xd2m, yd2m, x45d2m, y45d2m

if not keyword_set(thresh) then thresh=0.25

verbose = 0
sdev = sdev_der(der2,/SILENT,border=2, clip=3)
sdevx = sdev_der(xd2,/SILENT,border=2, clip=3)
sdevy = sdev_der(yd2,/SILENT,border=2, clip=3)
sdevx45 = sdev_der(x45d2,/SILENT,border=2, clip=3)
sdevy45 = sdev_der(y45d2,/SILENT,border=2, clip=3)

if (sdev eq -1 or sdevx eq -1 or sdevy eq -1 or sdevx45 eq -1 or sdevy45 eq -1) then return,-1

mas1 = where(mas eq 1., n)
print, 'Grouping nearest neighbors pixels'

if KEYWORD_SET(all_neighbours) then mas_label = label_region(mas, /ALL_NEIGHBORS, /ULONG) else mas_label = label_region(mas, /ULONG)	; Define Groups 
mas_indx = where(mas_label gt 0, nqg)
if (nqg le 0) then begin
  print,'No grouped mask pixels were found'
  return,-1
endif
print, "Number of Confirmed Groups ", nqg
sourced=fltarr(12,n)		; Array containing the coordinate of Pixels identified as center of sources 
				; Added also the save of the Absolute Curvature on the center of source along the four direction
				; Save also the minimum value of the curvature thresholded
ks = 0L

mas_sort = mas_label(mas_indx(sort(mas_label(mas_indx))))								; Order groups
mas_uniq = uniq(mas_sort)												; Group lists without repeated
ngrps =  n_elements(mas_uniq)
print, 'Found ', ngrps, ' different regions satisfing selected criteria'
mas_reg = mas_sort(mas_uniq)												; List of Groups ordered from single to multiple

for i=0L, ngrps-1 do begin
	
	g = where(mas_label eq mas_reg(i),ng)										; Get all pixels belonging to the same group
	
	int = fltarr(ng) & intx = fltarr(ng) & inty = fltarr(ng) & int45x = fltarr(ng) & int45y = fltarr(ng) 		; Build up the static arrays with all the pixel informations
	
	wheretomulti, mas_label, g, c_reg, r_reg									; c_reg and r_reg are the position of the array

	int = der2(g)		; Value of mean curvature for the group analized
    	intx = xd2(g)
    	inty = yd2(g)
    	int45x = x45d2(g)
    	int45y = y45d2(g)
	
	; by sergio
    	
	sub_a=a(g)		; Value of the intensity map in the group

;;;;;;;
	foundatleastone = 0
	
	for k=0,ng-1 do begin						; Identify Group Center -- Case there is one pixel "statistically significative" 
		
			dist = fltarr(ng)
			for w = 0, ng-1 do dist(w) = norm([c_reg(k),r_reg(k)]-[c_reg(w),r_reg(w)])
			qneig = where(dist gt 0 and dist lt 1.5)                				; To get the adiacent and the diagonal touching pixels
			
; by Sergio
			
;			if int(k)/sub_a(k) gt max(int(qneig)/sub_a(k))+(sdev/sub_a(k)) then begin		; Criteria to select a pixel as a source center 
;			if int(k) gt max(int(qneig)+0.5*sdev) then begin					; Criteria to select a pixel as a source center 

		    	\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\endif else begin
			  	
				if ( (int(k) gt max(int(qneig))+thresh*sdev) )   then begin	; here we check that  a point has higher derivative than its neighbour using the AVERAGE derivative
					if verbose eq 0 then begin
						print, "Determining Source Center using classical criteria on first neighbours (1 global image r.m.s. above other pixels)"
						verbose = 1
					endif	
					sourced(0,ks) = c_reg(k)
					sourced(1,ks) = r_reg(k)
							
					foundatleastone = 1
					ks = ks + 1L
			  	endif
			endelse
	endfor	
	
	
	if foundatleastone eq 0 then begin				; Identify Group Center -- No pixels with high curvature found, mean position of group pixels
 
      		sourced(0,ks)=total(c_reg)/ng
      		sourced(1,ks)=total(r_reg)/ng
		
		sourced(2,ks) = xd2(nearint(sourced(0,ks)),nearint(sourced(1,ks)))
		sourced(3,ks) = yd2(nearint(sourced(0,ks)),nearint(sourced(1,ks)))
		sourced(4,ks) = x45d2(nearint(sourced(0,ks)),nearint(sourced(1,ks)))
		sourced(5,ks) = y45d2(nearint(sourced(0,ks)),nearint(sourced(1,ks)))

		
		if keyword_set(local_thresh) then begin
			
				sourced(6,ks) =  xd2m(nearint(sourced(0,ks)),nearint(sourced(1,ks)))
				sourced(7,ks) =  yd2m(nearint(sourced(0,ks)),nearint(sourced(1,ks)))
				sourced(8,ks) =  x45d2m(nearint(sourced(0,ks)),nearint(sourced(1,ks)))
				sourced(9,ks) =  y45d2m(nearint(sourced(0,ks)),nearint(sourced(1,ks)))
			
			endif else begin
				
				sourced(6,ks) = nsigma*sdevx
				sourced(7,ks) = nsigma*sdevy
				sourced(8,ks) = nsigma*sdevx45
				sourced(9,ks) = nsigma*sdevy45
			
			endelse

		sourced(10,ks) = a(nearint(sourced(0,ks)),nearint(sourced(1,ks)))	; Number of the pixel group where the source belong
		sourced(11,ks) = mas_reg(i)	; Number of the pixel group where the source belong


      		ks=ks+1      		
		
	endif
	
								sourced(2,ks) = xd2(c_reg(k),r_reg(k))
;							sourced(3,ks) = yd2(c_reg(k),r_reg(k))
;							sourced(4,ks) = x45d2(c_reg(k),r_reg(k))
;							sourced(5,ks) = y45d2(c_reg(k),r_reg(k))
;							
;							if keyword_set(local_thresh) then begin
;							
;								sourced(6,ks) = xd2m(c_reg(k),r_reg(k))
;								sourced(7,ks) = yd2m(c_reg(k),r_reg(k))
;								sourced(8,ks) = x45d2m(c_reg(k),r_reg(k))
;								sourced(9,ks) = y45d2m(c_reg(k),r_reg(k))
;							
;							endif else begin
;								
;								sourced(6,ks) = nsigma*sdevx
;								sourced(7,ks) = nsigma*sdevy
;								sourced(8,ks) = nsigma*sdevx45
;								sourced(9,ks) = nsigma*sdevy45
;							
;							endelse
;							
							sourced(10,ks) = a(nearint(c_reg(k)),nearint(r_reg(k)))
							sourced(11,ks) = mas_reg(i)	; Number of the pixel group where the source belong

	
	
  		
endfor	

if (ks eq 0) then begin
  	print,'No sources found at detection stage'
  	return,-1
endif

sourced=sourced(*,0:ks-1)
source=sourced			; List of detected sources			

return, source

end
