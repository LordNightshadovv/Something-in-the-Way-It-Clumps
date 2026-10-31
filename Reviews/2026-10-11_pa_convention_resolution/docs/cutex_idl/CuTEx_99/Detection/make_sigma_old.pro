function make_sigma, ima, window=window, zero=zero
	
	; median absolute deviation (MAD) 
	
	sz = size(ima)
	
	if sz(0) eq 0 then begin
		print, 'Reading the image file'
		ima = readfits(ima,h)
		sz = size(ima)
	endif
	
	win_sz = size(window)

	if win_sz(0) eq 0 then begin
		window = [window, window]
	endif	
				
	sigmaframe = ima
	sigmaframe(*,*) = 0.
	medianframe = sigmaframe
	
	print, 'Evaluating standard deviation and absolute median deviation'
	print, 'This could take a while depending on the size of the map'
	print, 'Map size eq ', sz(1), ' times ', sz(2), ' pixels'
	
	for i = 0, sz(1) -1 do begin
		for j = 0, sz(2) -1 do begin
			
			xwin1 = max([i-window(0),0])
			xwin2 = min([i+window(0),sz(1)-1])
			ywin1 = max([j-window(1),0])
			ywin2 = min([j+window(1),sz(2)-1])
			
			subframe = ima(xwin1:xwin2,ywin1:ywin2)
			
			if keyword_set(zero) then begin
				pnts = where(subframe ne 0,cout)
				
				if cout gt 3 then begin 
				
					dummy = moment(subframe(pnts), sdev = sdev)
					dummy_med = median(subframe(pnts))
			
					
					sigmaframe(i,j) = sdev
					medianframe(i,j) = median(ABS(subframe(pnts) - median(subframe(pnts)) ))
				
				endif else begin
				
					sigmaframe(i,j) = 0.
					medianframe(i,j) = 0.
				
				endelse
					
			endif else begin
			
				dummy = moment(subframe, sdev = sdev)
				dummy_med = median(subframe)
			
					
				sigmaframe(i,j) = sdev
				medianframe(i,j) = median(ABS(subframe - median(subframe)))
			endelse
			
		endfor
	endfor

return, {sigmaframe:sigmaframe, medianframe:medianframe}

end	
			
	
