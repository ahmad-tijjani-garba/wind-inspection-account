import io, zipfile, numpy as np
from alarmbudget import xlsx
from experiments.confirm import truth

def test_xlsx_reader_types_gaps_and_shared_strings():
    b = io.BytesIO(); z = zipfile.ZipFile(b, "w")
    z.writestr("xl/sharedStrings.xml", "<sst><si><t>a&amp;b</t></si><si><r><t>x</t></r><r><t>y</t></r></si></sst>")
    z.writestr("xl/worksheets/sheet1.xml", '<sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="s"><v>1</v></c></row><row r="2"><c r="A2"><v>1.5</v></c><c r="B2" s="3"/><c r="C2" t="inlineStr"><is><t>q</t></is></c></row></sheetData>'); z.close()
    assert list(xlsx.read(b)) == [["a&b", None, "xy"], [1.5, None, "q"]]

def test_truth_windows_and_overlap():
    L = 2016; tr, fl = truth(2, 20000, [(0, 5000, 5200), (0, 6000, 6001), (1, 9000, 9001)], [(1, 100, 300)], L)
    assert fl == [(0, 5000 - L, 5000), (1, 9000 - L, 9000)]            # second fault on turbine 0 is within the first one's window: dropped
    assert (tr[0, 5000 - L:5000] == 1).all() and (tr[1, 9000 - L:9000] == 2).all()
    assert (tr[0, 5000:5632] == -1).all() and (tr[1, 100:732] == -1).all() and tr[1, 732] == 0 and tr[0, 0] == 0

def test_fault_too_early_is_ignored():
    tr, fl = truth(1, 9000, [(0, 1000, 1001)], [], 2016); assert fl == [] and (tr[0, 1000:1433] == -1).all()

def test_kelmarsh_blank_rows_never_shadow_a_reading():
    from experiments.prep_kelmarsh import signals
    b = io.BytesIO(); z = zipfile.ZipFile(b, "w"); H = "# note\n# Date and time,Power (kW),Other\n"
    z.writestr("a.csv", H + "2023-01-01 00:00:00,NaN,1\n2023-01-01 00:00:00,5,1\n2023-01-01 00:10:00,7,1\n2023-01-01 00:10:00,NaN,NaN\n2023-01-01 00:13:00,9,1\n")
    z.writestr("b.csv", H + "2023-01-01 00:00:00,5,1\n2023-01-01 00:00:00,6,1\n"); z.close(); z = zipfile.ZipFile(b)
    d, i = signals(z, "a.csv"); assert d["Power (kW)"].tolist() == [5, 7] and i["off_grid"] == 1 and i["blank"] == 2
    try: signals(z, "b.csv"); assert False
    except SystemExit: pass
