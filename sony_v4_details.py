from PIL import ImageDraw, ImageFont
from mini_isp.samples import SAMPLE_DIR
import numpy as np
from pathlib import Path
from PIL import Image
out=Path("docs/sony-v4")
images={k:Image.open(out/(k+".png")).convert("RGB") for k in ("V3","V4","AHD")}
images["Sony aligned"]=Image.open(SAMPLE_DIR/"sony_aligned.png").convert("RGB")
diff=abs(np.asarray(images["V4"],int)-np.asarray(images["V3"],int)).max(-1)
print(diff.size,(diff>0).sum(),(diff>=5).sum(),diff.max())
sheet=Image.new("RGB",(4*328+8,3*328+46),"#14191f")
draw=ImageDraw.Draw(sheet)
for col,(name,im) in enumerate(images.items()):
    x=8+328*col
    draw.text((x+4,8),name+"   /   400%",font=ImageFont.load_default(size=19),fill="#73e4cc" if name=="V4" else "white")
    for row,(u,v) in enumerate([(895,592),(636,481),(865,998)]):
        tile=im.crop((u-40,v-40,u+40,v+40))
        sheet.paste(tile.resize((320,320),Image.Resampling.NEAREST),(x,42+328*row))
        print(name,row,round(np.ptp(np.asarray(tile,dtype=float),axis=-1).mean(),2))
sheet.save(out/"details.png")
