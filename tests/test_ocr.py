from pdfedit.ocr import parse_hocr

HOCR = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><body>
<div class='ocr_page' title='bbox 0 0 1000 1000'>
 <div class='ocr_carea' title="bbox 10 10 500 120">
  <p class='ocr_par' title="bbox 10 10 500 120">
   <span class='ocr_line' title="bbox 10 10 500 50; baseline 0.01 -8; x_size 30">
    <span class='ocrx_word' title='bbox 10 12 100 50; x_wconf 95'>Hello</span>
    <span class='ocrx_word' title='bbox 120 12 220 42; x_wconf 40'><strong>world</strong></span>
   </span>
   <span class='ocr_line' title="bbox 10 80 300 120; baseline 0 -5">
    <span class='ocrx_word' title='bbox 10 80 300 120; x_wconf 90'> </span>
   </span>
  </p>
  <p class='ocr_par' title="bbox 10 200 500 240">
   <span class='ocr_header' title="bbox 10 200 500 240; baseline 0 -6">
    <span class='ocrx_word' title='bbox 10 200 200 240; x_wconf 88'>Title</span>
   </span>
  </p>
 </div>
</div></body></html>"""


def test_parse_hocr_structure_and_baseline():
    pars = parse_hocr(HOCR)
    assert len(pars) == 2  # the blank-only line is dropped, its paragraph survives
    line = pars[0].lines[0]
    assert [w.text for w in line.words] == ["Hello", "world"]
    assert line.words[1].conf == 40
    assert line.baseline == 42  # offset is relative to the bottom of the line box
    assert line.slope == 0.01
    assert pars[1].lines[0].words[0].text == "Title"
    assert pars[0].lines[0].ocr_par != pars[1].lines[0].ocr_par
