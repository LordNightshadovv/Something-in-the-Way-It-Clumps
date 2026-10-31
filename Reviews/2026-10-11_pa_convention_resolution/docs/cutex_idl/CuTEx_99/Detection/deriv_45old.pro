pro deriv_45,inar,x45,y45, derivate=derivate

nn1=n_elements(inar(0,*))
nn2=n_elements(inar(*,0))

x45=fltarr(nn2,nn1)
y45=fltarr(nn2,nn1)

x45(*,*)=0.
y45(*,*)=0.

;incr=sqrt(2.)
incr=1.

;costruzione di y45

for i=4,nn2-1 do begin
  if (i le nn1-1) then jstop=i else jstop=nn1-1
  aprov=fltarr(fix(jstop+1))
  dprov=fltarr(fix(jstop+1))
  indi=0
  for j=0,jstop do begin
    aprov(j)=inar(i-indi,j)
    ;print,i-indi,j
    indi=indi+1
  endfor
  if NOT KEYWORD_SET(derivate) then begin 
;  	print,'5 - points'
  	dprov(*)=deriv_5(deriv_5(aprov(*),hspace=incr),hspace=incr)
  endif else begin
;  	print,'3 - points'
	dprov(*)=deriv(deriv(aprov(*)))/(incr)^2
  endelse
  
  indi=0
  for j=0,jstop do begin
    y45(i-indi,j)=dprov(j)
    ;print,i-indi,j
    indi=indi+1
  endfor
endfor

i2=nn2-1

for j=1,nn1-5 do begin
  indj=0
  diff=(j+nn2-1)-(nn1-1)
  if (diff lt 0) then indistop=nn2-1 else indistop=nn2-1-diff
  aprov=fltarr(fix(indistop+1))
  dprov=fltarr(fix(indistop+1))
  for indi=0,indistop do begin
    aprov(indi)=inar(i2-indi,j+indj)
    ;print,i2-indi,j+indj
    if (j+indj lt nn1-1) then indj=indj+1 else indj=indj
  endfor
  if NOT KEYWORD_SET(derivate) then begin
;    	print,'5-points derivate'
	dprov(*)=deriv_5(deriv_5(aprov(*),hspace=incr),hspace=incr)
  endif else begin
;    	print,'3-points derivate'
	dprov(*)=deriv(deriv(aprov(*)))/(incr)^2
  endelse
  indj=0
  for indi=0,indistop do begin
    y45(i2-indi,j+indj)=dprov(indi)
    ;print,i2-indi,j+indj
    if (j+indj lt nn1-1) then indj=indj+1 else indj=indj
  endfor
endfor

;fine derivata y45


;costruzione di x45

for i=0,nn2-5 do begin
  diff=(i+nn1-1)-(nn2-1)
  if (diff lt 0) then jstop=nn1-1 else jstop=nn1-1-diff
  aprov=fltarr(fix(jstop+1))
  dprov=fltarr(fix(jstop+1))
  indi=0
  for j=0,jstop do begin
    aprov(j)=inar(i+indi,j)
    ;print,i+indi,j
    indi=indi+1
  endfor
  if NOT KEYWORD_SET(derivate) then begin
;	  print,'5-points derivate'
	  dprov(*)=deriv_5(deriv_5(aprov(*),hspace=incr),hspace=incr)
  endif else begin
;	  print,'3-points derivate'
	  dprov(*)=deriv(deriv(aprov(*)))/(incr)^2
  endelse
  indi=0
  for j=0,jstop do begin
    x45(i+indi,j)=dprov(j)
    ;print,i+indi,j
    indi=indi+1
  endfor
endfor

for j=1,nn1-5 do begin
  diff=(j+nn2-1)-(nn1-1)
  if (diff lt 0) then istop=nn2-1 else istop=nn2-1-diff
  aprov=fltarr(fix(istop+1))
  dprov=fltarr(fix(istop+1))
  indj=0
  for i=0,istop do begin
    aprov(i)=inar(i,j+indj)
    ;print,i,indj+j
    indj=indj+1
  endfor
  if NOT KEYWORD_SET(deriv) then begin
;  	print,'5-points derivate'
	dprov(*)=deriv_5(deriv_5(aprov(*),hspace=incr),hspace=incr)
  endif else begin
;  	print,'3-points derivate'
	dprov(*)=deriv(deriv(aprov(*)))/(incr)^2
  endelse
  indj=0
  for i=0,istop do begin
    x45(i,j+indj)=dprov(i)
    ;print,i,indj+j
    indj=indj+1
  endfor
endfor

;fine derivata x45

end
