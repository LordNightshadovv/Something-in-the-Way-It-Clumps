pro photometry_mode,LOAD=LOAD,SAVE=SAVE
	
version = ' 0.99'
	
  photometry_base_dir=GETENV('photometry_base_dir');
  
  print, "-------------------------------------------------------------------"
  print, "Welcome to the Procedure to Load CuTEx on your IDL session."
  print, "This is the only procedure that is currently manteined"
  print, "-------------------------------------------------------------------"
  if KEYWORD_SET(RESTORE) and KEYWORD_SET(SAVE) then begin
    print,'KZ! BUG'
    goto,fine
  endif

  ;; --


  if KEYWORD_SET(LOAD) then begin
    print,"LOAD ... photometry mode ... "
    SAVE_PROMPT___PHOT_MODE=!PROMPT
    print,'HELLO, Welcome in photometry mode - Loaded the CuTEx last stable version - Current '+version
    !PROMPT = 'HIDL-PHOT> '
    restore,photometry_base_dir+"/photometry_mode.sav"
  endif



  if KEYWORD_SET(SAVE) then begin
  print, "Saving the last version still in test - Current "+version
;  z = execute('@'+photometry_base_dir+'/phot_pack_99.lis')
  save, $
	'INSIDE', 'NEARINT', 'PAD_PARAMETER', 'PIX_DIST', 'WHERETOMULTI', 'GAUSS1', 'GAUSS1P', 'GAUSS2', $
	'CEPHES_SETMACHAR', 'CEPHES_POLEVL', 'CEPHES_NDTRI', 'CEPHES_IGAM', 'CEPHES_IGAMC', 'CEPHES_IGAMI', 'MPCHILIM', $
	'CEPHES_SETMACHAR', 'CEPHES_IGAM', 'CEPHES_IGAMC', 'MPCHITEST', 'MPCURVEFIT_EVAL', 'MPCURVEFIT', $
        'MPFIT_DUMMY', 'MPFIT_RESETPROF', 'MPFIT_SETMACHAR', 'MPFIT_CALL', 'MPFIT_FDJAC2', 'MPFIT_ENORM', 'MPFIT_QRFAC', $
        'MPFIT_QRSOLV', 'MPFIT_LMPAR', 'MPFIT_TIE', 'MPFIT_DEFPRINT','MPFIT_DEFITER', 'MPFIT_PARINFO', 'MPFIT_COVAR', 'MPFIT', $
     	'MPFIT2DFUN_EVAL', 'MPFIT2DFUN', 'MPFIT2DPEAK_U', 'MPFIT2DPEAK_GAUSS', 'MPFIT2DPEAK_LORENTZ', 'MPFIT2DPEAK_MOFFAT',$
      	'MPFIT2DPEAK', 'MPFITELLIPSE_U', 'MPFITELLIPSE_EVAL', 'MPFITELLIPSE', 'MPEVALEXPR', 'MPFITEXPR_EVAL',$
      	'MPFITEXPR', 'MPFITFUN_EVAL', 'MPFITFUN_CASH', 'MPFITFUN', 'MPFITPEAK_U', 'MPFITPEAK_GAUSS', 'MPFITPEAK_LORENTZ', $
      	'MPFITPEAK_MOFFAT', 'MPFITPEAK', 'CEPHES_SETMACHAR', 'CEPHES_INCBET', 'CEPHES_INCBCF', 'CEPHES_INCBD',$
      	'CEPHES_PSERIES', 'MPFTEST', 'CEPHES_SETMACHAR', 'CEPHES_POLEVL', 'CEPHES_NDTRI',$
      	'MPNORMLIM', 'CEPHES_SETMACHAR', 'CEPHES_POLEVL', 'CEPHES_SET_ERF_COMMON', 'CEPHES_ERFC', 'CEPHES_ERF',$
      	'MPNORMTEST','SETFITPARM_EVENTS', 'SETFITPARM', 'TNMIN_DUMMY','TNMIN_SETMACHAR', 'TNMIN_PARINFO',$
      	'TNMIN_TIE', 'TNMIN_AUTODER', 'TNMIN_CALL', 'TNMIN_ENORM', 'TNMIN_INITPC', 'TNMIN_SSBFGS','TNMIN_MSOLVE',$
      	'TNMIN_GTIMS', 'TNMIN_NDIA3', 'TNMIN_FIX', 'TNMIN_MODLNP', 'TNMIN_STEP1', 'TNMIN_GETPTC', 'TNMIN_LINDER',$
      	'TNMIN_DEFITER', 'TNMIN', 'MAKE_MASK', 'READ_REGION', 'FIT_ELLIPSE','CHECK_NAN','DERIV_45', 'DERIV_5', $
      	'SDEV_DER', 'FIND_SOURCES', 'IM_DERIV', 'IM_LOCAL_THRESH', 'IM_THRESHOLD', 'REMOVE_REGIONS', 'REMOVE_REGIONS_NEW', $
		'SAVE_REG', 'SOU_SIZE', 'MAKE_SIGMA', 'NEIGH_SINGLE', 'DETECTION', $
		'CHECK_MASK', 'FIT_DERIV', 'MPFIT_PLANE', 'MPFIT_PLANE_2ORD', 'MPFIT_PLANE_POINTS',$
      	'MULTI_FUNCT_BACK', 'MULTI_FUNCT', 'PLANE_FUNCT', 'QUADRIC_FUNCT', 'PIX_DIST', 'GRP_SRC',$
      	'MAKE_GAUSS', 'RES_PHOTO', 'PIX_DIST', 'GROUP_SOURCES', 'MPFIT_GAUSSIANS', 'EXTRACT_PHOTO',$
		'MAKE_SIGMA', 'NEIGH_SINGLE', $
    filename=photometry_base_dir+'/photometry_mode.sav',/ROUTINES
  endif




print, "-------------------------------------------------------------------"
print, "The procedures are loaded from the save files in the directory"
print,  photometry_base_dir
print, "Please check it is the correct directory"
fine:


end




