"""Exporta el informe verificado a PDF; requiere requirements-informe.txt."""
from pathlib import Path
import html
import json

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parents[1]


def text(value):
    if isinstance(value, float):
        value = f"{value:.6f}"
    return html.escape(str(value).replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-"))


def main():
    source = json.loads((ROOT / "docs/informe_datos.json").read_text(encoding="utf-8"))
    folder = ROOT / "output/pdf"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "Informe_Modelos_Solar_Aruba.pdf"
    width, height = A4
    ink, navy, teal = colors.HexColor("#173246"), colors.HexColor("#12394a"), colors.HexColor("#207c88")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=navy, spaceAfter=12))
    styles.add(ParagraphStyle(name="ReportBody", fontName="Helvetica", fontSize=9, leading=12, textColor=ink, spaceAfter=7))
    styles.add(ParagraphStyle(name="ReportCell", fontName="Helvetica", fontSize=8, leading=10, textColor=ink))
    styles.add(ParagraphStyle(name="ReportHeader", fontName="Helvetica-Bold", fontSize=8, leading=10, textColor=colors.white))
    styles.add(ParagraphStyle(name="ReportCaption", fontName="Helvetica", fontSize=7.5, leading=10, textColor=colors.HexColor("#526573"), spaceAfter=7))
    usable = width-76
    story = []
    for number, page in enumerate(source["pages"]):
        if number: story.append(PageBreak())
        story.append(Paragraph(text(page["title"]), styles["ReportTitle"]))
        if number == 0:
            story.append(Paragraph("SOLAR ARUBA | Equipo de proyecto | Cierre: "+source["date"], styles["ReportCaption"]))
        for block in page["blocks"]:
            if block["type"] == "paragraph":
                story.append(Paragraph(text(block["text"]), styles["ReportBody"]))
            elif block["type"] == "table":
                columns = len(block["headers"])
                fractions = {2:[.34,.66], 3:[.19,.33,.48], 4:[.29,.24,.24,.23],
                             5:[.17,.25,.14,.22,.22], 6:[.25,.17,.13,.15,.15,.15],
                             7:[.13,.14,.11,.15,.15,.16,.16]}.get(columns, [1/columns]*columns)
                rows = [[Paragraph(text(v), styles["ReportHeader"]) for v in block["headers"]]]
                rows.extend([[Paragraph(text(v), styles["ReportCell"]) for v in row] for row in block["rows"]])
                table = Table(rows, colWidths=[usable*x for x in fractions], repeatRows=1, hAlign="LEFT")
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0,0),(-1,0),navy),
                    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#edf4f6"),colors.white]),
                    ("VALIGN",(0,0),(-1,-1),"TOP"),
                    ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5),
                    ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
                    ("LINEBELOW",(0,0),(-1,0),.7,teal),
                    ("LINEBELOW",(0,-1),(-1,-1),.3,colors.HexColor("#a6bdc7")),
                ]))
                story.extend([table,Spacer(1,9)])
            elif block["type"] == "figure":
                path = ROOT / block["path"]
                image_width, image_height = ImageReader(str(path)).getSize()
                scale = min(445/image_width, 178/image_height)
                picture = Image(str(path),width=image_width*scale,height=image_height*scale)
                picture.hAlign = "CENTER"
                story.extend([picture, Spacer(1,3), Paragraph(text(block["caption"]),styles["ReportCaption"])])
    def frame(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(teal); canvas.setLineWidth(1)
        canvas.line(38,height-30,width-38,height-30)
        canvas.setFont("Helvetica-Bold",8); canvas.setFillColor(navy)
        canvas.drawString(38,height-23,"SOLAR ARUBA - MODELOS Y REPRODUCIBILIDAD")
        canvas.setFillColor(colors.HexColor("#526573")); canvas.setFont("Helvetica",7)
        canvas.drawString(38,23,"Energia estimada y clasificacion de imagenes - "+source["date"])
        canvas.drawRightString(width-38,23,f"Pagina {doc.page}")
        canvas.restoreState()
    doc = SimpleDocTemplate(str(output),pagesize=A4,leftMargin=38,rightMargin=38,topMargin=49,bottomMargin=37,
                            title=source["title"],author="Equipo Solar Aruba")
    doc.build(story,onFirstPage=frame,onLaterPages=frame)
    print(output)


if __name__ == "__main__": main()
