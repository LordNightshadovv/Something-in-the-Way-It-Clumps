from pathlib import Path
import hashlib,json
root=Path.cwd(); run=root/'Runs/2026-10-20_g3_v1'
if (run/'original_sha256.json').exists(): raise RuntimeError('Setup already performed; use the saved scripts directly.')
p=root/'Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table'
src=p/'ellipse_footprint_filter/filter_catalogs_by_ellipse.py'
files=[src,root/'crossmatch_surveys.py',root/'matching_config.yaml',p/'higal_parent_clumps_v1.csv']+list((p/'ellipse_footprint_filter/outputs/full').glob('*.parquet'))
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
(run/'original_sha256.json').write_text(json.dumps({str(f):digest(f) for f in files},indent=2))
s=src.read_text().replace('PROJECT = HERE.parents[3]','PROJECT = HERE.parents[2]')
s=s.replace('east, north = centers.spherical_offsets_to(sources)','east, north = centers.galactic.spherical_offsets_to(sources.galactic)')
s=s.replace('along_a = east_arcsec * np.sin(angle) + north_arcsec * np.cos(angle)','along_a = -east_arcsec * np.cos(angle) + north_arcsec * np.sin(angle)')
s=s.replace('along_b = east_arcsec * np.cos(angle) - north_arcsec * np.sin(angle)','along_b = east_arcsec * np.sin(angle) + north_arcsec * np.cos(angle)')
a=s.index('def validate_synthetic_geometry()');b=s.index('\ndef run_pipeline(',a)
s=s[:a]+'''def validate_synthetic_geometry() -> dict[str, object]:
    """Exercise actual filter using independently constructed Galactic axis points."""
    records = []
    survey = SurveyInput("test", Path("unused"), "id", "clump", "ra", "dec", "parquet")
    for lon, lat in [(0., 0.), (359.999, .5), (120., -30.)]:
        center = SkyCoord(l=lon*u.deg, b=lat*u.deg, frame="galactic")
        ic = center.icrs
        for A, B in [(40., 20.), (20., 40.)]:
            for P in [0., 39.6, 90., -35., 219.6]:
                geo = {"1": {"ra": ic.ra.deg, "dec": ic.dec.deg, "a": A/2, "b": B/2, "pa": P}}
                for axis, bearing, radius in [("A", P-90, A/2), ("B", P, B/2)]:
                    # Directional bearings are independently defined N through E.
                    for factor in [.5, .99999, 1.01]:
                        point = center.directional_offset_by(bearing*u.deg, radius*factor*u.arcsec).icrs
                        frame = pd.DataFrame({"id":["x"],"clump":["1"],"ra":[point.ra.deg],"dec":[point.dec.deg]})
                        q, sep, inside, status, ids = ellipse_values(frame, survey, geo, {})
                        assert abs(q[0]-factor**2) < 2e-8, (lon,lat,A,B,P,axis,factor,q)
                        assert bool(inside[0]) == (factor<=1), (P,axis,factor,q)
                        records.append({"l":lon,"b":lat,"A":A,"B":B,"PA":P,"axis":axis,"radius_factor":factor,"q":float(q[0])})
    return {"pass":True,"test_count":len(records),"cases":records}

''' + s[b:]
s=s.replace('output_dir.mkdir(parents=True, exist_ok=True)','output_dir.mkdir(parents=True, exist_ok=True)\n    if any(output_dir.glob("*.parquet")):\n        raise FileExistsError(f"Refusing to replace existing outputs: {output_dir}")')
s=s.replace('degrees north through east; PA is along Molinari axis a/FWHMA; preserve axis labels','G3: degrees Galactic west toward Galactic north, counterclockwise on north-up maps; PA is along stored axis A even when A<B')
s=s.replace('Astropy SkyCoord.spherical_offsets_to and SkyCoord.separation (ICRS), units arcsec','Astropy Galactic spherical_offsets_to; ICRS great-circle separation; units arcsec')
s=s.replace('x_A=E*sin(PA)+N*cos(PA); y_B=E*cos(PA)-N*sin(PA)','x_A=-E_gal*cos(PA)+N_gal*sin(PA); y_B=E_gal*sin(PA)+N_gal*cos(PA)')
(run/'scripts/filter_catalogs_g3.py').write_text(s)
s=(root/'crossmatch_surveys.py').read_text().replace('ROOT = Path(__file__).resolve().parent','ROOT = Path(__file__).resolve().parents[3]')
s=s.replace('The ellipse membership PA axis-A assumption is unresolved. The output compares current and +90 degree orientation using original 65-arcsec pairings for all three surveys. This is sensitivity only and cannot determine the correct convention.','G3 is adopted for this separately versioned run; see ../DECISION.md and ../membership_comparison.json. Stored A/B are preserved. The old E0-only PA sensitivity implementation is not applicable to this run.')
s=s.replace('PA pass skipped by command line.','Historical E0/+90 sensitivity intentionally skipped; G3 versus historical E0 membership is audited separately.')
s=s.replace('5. Resolve or retain the ellipse PA axis convention sensitivity; keep source matching independent of it.','5. Manually validate the adopted G3 geometry and changed boundary cases in the regenerated walkthrough.')
(run/'scripts/crossmatch_surveys_g3.py').write_text(s)
print('Setup complete; historical SHA256 recorded.')
