// Fill Zotero's "Journal Abbr" field with AAS/ADS journal abbreviations.
//
// HOW TO RUN (Zotero 7):
//   1. Back up first: Zotero → Settings → Advanced → Files and Folders → Show Data Directory,
//      then copy zotero.sqlite somewhere safe (with Zotero closed).
//   2. Tools → Developer → Run JavaScript.
//   3. Paste this whole file, tick "Run as async function", press Run.
//   4. With DRY_RUN = true (default) nothing is changed; the result pane lists
//      what WOULD change and which journal names were not recognised.
//   5. If the list looks right, set DRY_RUN = false and run again.
//
// Only "Journal Article" items are touched, and only the Journal Abbr field.
// Matching is by exact (normalised) journal name or existing abbreviation;
// unknown journals are reported, never guessed.

const DRY_RUN = true;
const SCOPE = 'selected'; // 'selected' = items selected in the middle pane; 'library' = whole My Library

// Sources:
//   [T] AASTeX 7.0.1 aastex701.cls journal macros (CTAN), e.g. \apj -> ApJ
//   [A] ADS bibstem, which AAS's references page says to use ("ADS bibliographic codes");
//       used where AASTeX's macro prints an older non-ADS form, or the journal is not in AASTeX.
//       [A] entries are from ADS conventions as known to the author of this script, not from a
//       downloaded ADS list (ADS's list pages were behind a CAPTCHA). Check unfamiliar ones.
// Each entry: [abbreviation, [names and variants...]]
const TABLE = [
  ['AJ', ['Astronomical Journal']], // [T]
  ['PSJ', ['Planetary Science Journal']], // [T]
  ['ARA&A', ['Annual Review of Astronomy and Astrophysics', 'Annu. Rev. Astron. Astrophys.']], // [T]
  ['ApJ', ['Astrophysical Journal', 'Astrophys. J.', 'Astrophys J']], // [T]
  ['ApJL', ['Astrophysical Journal Letters', 'Astrophysical Journal, Letters', 'Astrophys. J. Lett.', 'Astrophys. J. Letters', 'ApJ Letters']], // [T]
  ['ApJS', ['Astrophysical Journal Supplement Series', 'Astrophysical Journal Supplement', 'Astrophysical Journal, Supplement', 'Astrophys. J. Suppl. Ser.', 'Astrophys. J. Suppl.']], // [T]
  ['ApOpt', ['Applied Optics', 'Appl. Opt.']], // [T]
  ['Ap&SS', ['Astrophysics and Space Science', 'Astrophys. Space Sci.']], // [T]
  ['A&A', ['Astronomy and Astrophysics', 'Astronomy & Astrophysics', 'Astron. Astrophys.']], // [T]
  ['A&ARv', ['Astronomy and Astrophysics Review', 'Astronomy and Astrophysics Reviews', 'Astron. Astrophys. Rev.']], // [A] (AASTeX prints "A&A Rv")
  ['A&AS', ['Astronomy and Astrophysics Supplement Series', 'Astronomy and Astrophysics, Supplement', 'Astron. Astrophys. Suppl. Ser.']], // [T]
  ['AZh', ['Astronomicheskii Zhurnal']], // [T]
  ['BAAS', ['Bulletin of the American Astronomical Society', 'Bulletin of the AAS']], // [T]
  ['Icarus', ['Icarus']], // [T]; AAS page names Icarus as an exception to ADS codes
  ['JAAVSO', ['Journal of the American Association of Variable Star Observers']], // [T]
  ['JRASC', ['Journal of the Royal Astronomical Society of Canada', 'Journal of the RAS of Canada']], // [T]
  ['MmRAS', ['Memoirs of the Royal Astronomical Society', 'Memoirs of the RAS']], // [T]
  ['MNRAS', ['Monthly Notices of the Royal Astronomical Society', 'Monthly Notices of the Royal Astronomical Society: Letters', 'Monthly Notices of the Royal Astronomical Society Letters', 'Monthly Notices of the RAS', 'Mon. Not. R. Astron. Soc.', 'Mon Not R Astron Soc']], // [T]
  ['PhRvA', ['Physical Review A', 'Phys. Rev. A']], // [T]
  ['PhRvB', ['Physical Review B', 'Phys. Rev. B']], // [T]
  ['PhRvC', ['Physical Review C', 'Phys. Rev. C']], // [T]
  ['PhRvD', ['Physical Review D', 'Phys. Rev. D']], // [T]
  ['PhRvE', ['Physical Review E', 'Phys. Rev. E']], // [T]
  ['PhRvL', ['Physical Review Letters', 'Phys. Rev. Lett.']], // [T]
  ['PASP', ['Publications of the Astronomical Society of the Pacific', 'Publications of the ASP', 'Publ. Astron. Soc. Pac.']], // [T]
  ['PASJ', ['Publications of the Astronomical Society of Japan', 'Publications of the ASJ', 'Publ. Astron. Soc. Jpn.', 'Publ. Astron. Soc. Japan']], // [T]
  ['QJRAS', ['Quarterly Journal of the Royal Astronomical Society']], // [T]
  ['S&T', ['Sky and Telescope', 'Sky & Telescope']], // [T]
  ['SoPh', ['Solar Physics', 'Sol. Phys.']], // [T]
  ['SvA', ['Soviet Astronomy']], // [A] (AASTeX prints "Soviet Ast.")
  ['SSRv', ['Space Science Reviews', 'Space Sci. Rev.']], // [T]
  ['ZA', ['Zeitschrift fur Astrophysik', 'Zeitschrift fuer Astrophysik']], // [T]
  ['Natur', ['Nature']], // [A] (AASTeX prints "Nature")
  ['IAUC', ['IAU Circulars', 'International Astronomical Union Circulars']], // [T]
  ['BAN', ['Bulletin of the Astronomical Institutes of the Netherlands']], // [T]
  ['FCPh', ['Fundamentals of Cosmic Physics', 'Fundamental Cosmic Physics']], // [T]
  ['GeCoA', ['Geochimica et Cosmochimica Acta', 'Geochim. Cosmochim. Acta']], // [A] (AASTeX prints "GeoCoA")
  ['GeoRL', ['Geophysical Research Letters', 'Geophys. Res. Lett.']], // [A] (AASTeX prints "Geophys. Res. Lett.")
  ['JChPh', ['Journal of Chemical Physics', 'J. Chem. Phys.']], // [T]
  ['JGR', ['Journal of Geophysical Research']], // [A]
  ['JGRA', ['Journal of Geophysical Research: Space Physics', 'J. Geophys. Res. Space Phys.']], // [A]
  ['JGRE', ['Journal of Geophysical Research: Planets', 'J. Geophys. Res. Planets']], // [A]
  ['JQSRT', ['Journal of Quantitative Spectroscopy and Radiative Transfer', 'J. Quant. Spectrosc. Radiat. Transf.']], // [T]
  ['MmSAI', ['Memorie della Societa Astronomica Italiana']], // [A] (AASTeX prints "Mem. Soc. Astron. Italiana")
  ['NuPhA', ['Nuclear Physics A', 'Nucl. Phys. A']], // [T]
  ['PhR', ['Physics Reports', 'Phys. Rep.']], // [T]
  ['PhyS', ['Physica Scripta', 'Phys. Scr.']], // [T]
  ['P&SS', ['Planetary and Space Science', 'Planet. Space Sci.']], // [A] (AASTeX prints "Planet. Space Sci.")
  ['AcA', ['Acta Astronomica', 'Acta Astron.']], // [T]
  ['ChA&A', ['Chinese Astronomy and Astrophysics']], // [T]
  ['ChJA&A', ['Chinese Journal of Astronomy and Astrophysics']], // [T]
  ['JCAP', ['Journal of Cosmology and Astroparticle Physics', 'J. Cosmol. Astropart. Phys.']], // [T]
  ['NewA', ['New Astronomy', 'New Astron.']], // [T]
  ['NewAR', ['New Astronomy Reviews', 'New Astronomy Review', 'New Astron. Rev.']], // [T]
  ['PASA', ['Publications of the Astronomical Society of Australia', 'Publ. Astron. Soc. Aust.']], // [T]
  ['RMxAA', ['Revista Mexicana de Astronomia y Astrofisica', 'Rev. Mex. Astron. Astrofis.']], // [T]
  ['M&PS', ['Meteoritics and Planetary Science', 'Meteoritics & Planetary Science', 'Meteorit. Planet. Sci.']], // [T]
  // Not in AASTeX; ADS bibstems [A]:
  ['Sci', ['Science']],
  ['SciA', ['Science Advances', 'Sci. Adv.']],
  ['NatAs', ['Nature Astronomy', 'Nat. Astron.']],
  ['NatPh', ['Nature Physics', 'Nat. Phys.']],
  ['NatCo', ['Nature Communications', 'Nat. Commun.']],
  ['PNAS', ['Proceedings of the National Academy of Sciences', 'Proceedings of the National Academy of Sciences of the United States of America', 'Proc. Natl. Acad. Sci. U.S.A.', 'Proc. Natl. Acad. Sci.']],
  ['RNAAS', ['Research Notes of the AAS', 'Research Notes of the American Astronomical Society']],
  ['LRR', ['Living Reviews in Relativity', 'Living Rev. Relativ.']],
  ['CQGra', ['Classical and Quantum Gravity', 'Class. Quantum Grav.', 'Class. Quantum Gravity']],
  ['RvMP', ['Reviews of Modern Physics', 'Rev. Mod. Phys.']],
  ['PhRvX', ['Physical Review X', 'Phys. Rev. X']],
  ['PhLB', ['Physics Letters B', 'Phys. Lett. B']],
  ['JHEP', ['Journal of High Energy Physics', 'J. High Energy Phys.']],
  ['EPJC', ['European Physical Journal C', 'Eur. Phys. J. C']],
  ['AN', ['Astronomische Nachrichten', 'Astron. Nachr.']],
  ['ExA', ['Experimental Astronomy', 'Exp. Astron.']],
  ['JApA', ['Journal of Astrophysics and Astronomy', 'J. Astrophys. Astron.']],
  ['A&C', ['Astronomy and Computing', 'Astron. Comput.']],
  ['JATIS', ['Journal of Astronomical Telescopes, Instruments, and Systems', 'J. Astron. Telesc. Instrum. Syst.']],
  ['RAA', ['Research in Astronomy and Astrophysics', 'Res. Astron. Astrophys.']],
  ['Galax', ['Galaxies']],
  ['Univ', ['Universe']],
  ['FrASS', ['Frontiers in Astronomy and Space Sciences', 'Front. Astron. Space Sci.']],
  ['OJAp', ['Open Journal of Astrophysics', 'Open J. Astrophys.']],
  ['JOSS', ['Journal of Open Source Software', 'J. Open Source Softw.']],
  ['ARep', ['Astronomy Reports', 'Astron. Rep.']],
  ['AstL', ['Astronomy Letters', 'Astron. Lett.']],
  ['AdSpR', ['Advances in Space Research', 'Adv. Space Res.']],
  ['E&PSL', ['Earth and Planetary Science Letters', 'Earth Planet. Sci. Lett.']],
  ['AsBio', ['Astrobiology']],
  ['IJAsB', ['International Journal of Astrobiology', 'Int. J. Astrobiol.']],
];

function norm(s) {
  return (s || '').replace(/&amp;/gi, '&')
    .normalize('NFKD').replace(/[̀-ͯ]/g, '') // drop accents
    .toLowerCase()
    .replace(/&/g, ' and ')
    .replace(/[^a-z0-9]+/g, ' ')
    .replace(/\b(the|of|and|in|for|de|y|et|della|fur|fuer)\b/g, ' ') // ignore filler words
    .replace(/\s+/g, ' ')
    .trim();
}

const MAP = new Map();
for (const [abbr, names] of TABLE) {
  for (const key of [abbr, ...names].map(norm)) {
    if (MAP.has(key) && MAP.get(key) !== abbr) throw new Error(`Ambiguous key "${key}": ${MAP.get(key)} vs ${abbr}`);
    MAP.set(key, abbr);
  }
}

async function run(Zotero, ZoteroPane) {
  const items = SCOPE === 'selected'
    ? ZoteroPane.getSelectedItems()
    : await Zotero.Items.getAll(Zotero.Libraries.userLibraryID, false, false);
  const changes = [];
  const unknown = new Map();
  for (const item of items) {
    if (!item.isRegularItem() || item.itemType !== 'journalArticle') continue;
    const title = item.getField('publicationTitle');
    const current = item.getField('journalAbbreviation');
    const target = MAP.get(norm(title)) || MAP.get(norm(current));
    if (!target) {
      const k = title || current || '(no journal name)';
      unknown.set(k, (unknown.get(k) || 0) + 1);
      continue;
    }
    if (current === target) continue;
    changes.push(`${title || '(no title)'}: "${current}" -> "${target}"`);
    if (!DRY_RUN) {
      item.setField('journalAbbreviation', target);
      await item.saveTx();
    }
  }
  return [
    `${DRY_RUN ? 'DRY RUN, nothing changed' : 'APPLIED'}; scope: ${SCOPE}; ${items.length} items scanned`,
    `${changes.length} item(s) ${DRY_RUN ? 'would change' : 'changed'}:`,
    ...changes.map((c) => '  ' + c),
    `Unrecognised journals (fill Journal Abbr by hand from ADS):`,
    ...[...unknown].sort().map(([k, n]) => `  ${k} (${n})`),
  ].join('\n');
}

if (typeof module !== 'undefined') module.exports = { norm, MAP, run };
else return await run(Zotero, ZoteroPane);
