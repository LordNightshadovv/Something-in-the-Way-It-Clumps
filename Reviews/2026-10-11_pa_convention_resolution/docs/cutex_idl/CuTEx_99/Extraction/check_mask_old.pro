function check_mask, im_mask, windowcenter, dmax, sources, verbose=verbose

; Cut the same subimage that will be used for the mpfit_gaussians

xdmax=dmax(0)
ydmax=dmax(1)

windowcenter=nearint(windowcenter)

xwin1=max([nearint(windowcenter(0))-xdmax,1])
xwin2=min([nearint(windowcenter(0))+xdmax,n_elements(im_mask(*,0))-1])
ywin1=max([nearint(windowcenter(1))-ydmax,1])
ywin2=min([nearint(windowcenter(1))+ydmax,n_elements(im_mask(0,*))-1])

subima = im_mask(xwin1:xwin2,ywin1:ywin2)

if KEYWORD_SET(verbose) then begin

	print, "Checking "+strcompress(string(n_elements(sources)),/REMOVE_ALL)+" sources"
	print, "Sources ID:"
	print, sources

endif

mask = subima
mask(*,*) = 1.
maskbck = subima
maskbck(*,*) = 1.

indx = where(subima eq 0, complement=nindx, NCOMPLEMENT=nozeronindx)

vtmp = subima(nindx(sort(subima(nindx))))
valsour = vtmp(uniq(vtmp))

;print, "VAL SOURCE ", valsour
;CHECK IF EMPTY STOP. Putting an IF

if nozeronindx ne 0 then begin

maskbck(nindx) = 1E5

for j=0, n_elements(sources) - 1 do begin
	indx_ = where(subima(nindx) eq sources(j), counts, COMPLEMENT=nnindx, NCOMPLEMENT=nnnindx)
	if (counts gt 0 and nnnindx gt 0) then nindx = nindx(nnindx)

endfor 

;mask(nindx) = 1E5 
;if NOT (nnnindx eq 0 and n_elements(valsour) eq 1) then mask(nindx) = 1E5 
if NOT (nnnindx eq 0 and n_elements(valsour) eq n_elements(sources)) then mask(nindx) = 1E5 

endif
return, {mask:mask, maskbck:maskbck}

end
