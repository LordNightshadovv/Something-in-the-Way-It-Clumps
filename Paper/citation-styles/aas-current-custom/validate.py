from pathlib import Path
from lxml import etree as E
import rnc2rng
p=Path(__file__).resolve().parent
schema=E.RelaxNG(E.fromstring(rnc2rng.dumps(rnc2rng.load(str(p/'sources/schema-1.0.2/schemas/styles/csl.rnc'))).encode()))
import sys
doc=E.parse(str(p/(sys.argv[1] if len(sys.argv)>1 else 'the-astrophysical-journal-aas-current-custom.csl')))
schema.assertValid(doc)
print('PASS: XML parsing and CSL 1.0.2 Relax NG validation')
from lxml import isoschematron
schematron=isoschematron.Schematron(E.parse(str(p/'sources/schema-1.0.2/schemas/styles/csl.sch')),store_report=True)
schematron.assertValid(doc)
print('PASS: CSL Schematron semantic checks')
