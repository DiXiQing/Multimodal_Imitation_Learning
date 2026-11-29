import fs from 'node:fs/promises';
import { createRequire } from 'node:module';
const require=createRequire('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/node/package.json');
const {Workbook,SpreadsheetFile}=require('@oai/artifact-tool');
const dir='C:/MineApp/Code/Multimodal_Imitation_Learning/outputs/realtime_cube_size_20261129';
const data=JSON.parse(await fs.readFile(dir+'/results.json','utf8'));
const wb=Workbook.create();
const modelNames={'Function':'Function Approximation','MLP 5f':'MLP (5 frames)','LSTM Full':'LSTM (Full)'};
const summary=wb.worksheets.add('Combined summary');summary.showGridLines=false;
summary.getRange('A1').values=[['Combined real-time results — two participants']];
summary.getRange('A2:F2').merge();summary.getRange('A2').values=[['Real-time results pooled across two participants: 54 trials per size; mean ± sample SD across trials.']];
summary.getRange('A2').format.wrapText=true;summary.getRange('A2').format.rowHeight=36;
summary.getRange('A4:F4').values=[['Cube size','Model','n trials','MAE [mm]','RMSE [mm]','R²']];
const combined=[];
for(const size of [20,30,40])for(const model of ['Function','MLP 5f','LSTM Full']){
 const a=data.rows.filter(r=>r[1]===size&&r[2]===model);const n=a.reduce((s,r)=>s+r[3],0);const stats=[];
 for(const i of [4,6,8]){const mean=a.reduce((s,r)=>s+r[3]*r[i],0)/n;const variance=a.reduce((s,r)=>s+(r[3]-1)*r[i+1]**2+r[3]*(r[i]-mean)**2,0)/(n-1);stats.push([mean,Math.sqrt(variance)]);}
 combined.push([size+' mm',modelNames[model],n,...stats.map((r,i)=>r[0].toFixed(i===2?3:2)+' ± '+r[1].toFixed(i===2?3:2))]);
}
summary.getRange('A5:F13').values=combined;
summary.getRange('A15:F15').merge();summary.getRange('A15').values=[['SD includes within-participant and between-participant differences; it is not SD across two participant means.']];summary.getRange('A15').format.wrapText=true;summary.getRange('A15').format.rowHeight=36;
summary.getRange('A1:F15').format.font.name='Arial';summary.getRange('A1:F15').format.font.size=11;summary.getRange('A1').format.font.size=16;summary.getRange('A1').format.font.bold=true;
summary.getRange('A4:F4').format.fill='#102D45';summary.getRange('A4:F4').format.font.color='#FFFFFF';summary.getRange('A4:F4').format.font.bold=true;
summary.getRange('A:A').format.columnWidth=14;summary.getRange('B:B').format.columnWidth=30;summary.getRange('C:C').format.columnWidth=12;summary.getRange('D:F').format.columnWidth=22;summary.getRange('A4:F13').format.rowHeight=30;
for(let row=5;row<=13;row++)if(Math.floor((row-5)/3)%2===0)summary.getRange(`A${row}:F${row}`).format.fill='#EDF3F7';

for(let p=0;p<2;p++){
 const sh=wb.worksheets.add(p===0?'Participant 1 - D1':'Participant 2 - Song');sh.showGridLines=false;
 const r=data.rows.filter(x=>x[0]===data.sources[p][0]);
 sh.getRange('A1').values=[[data.sources[p][0]+' — Real-time prediction by cube size']];
 sh.getRange('A2').values=[['Real-time evaluation; mean ± sample SD across 27 trials per cube size (81 per participant).']];
 sh.getRange('A4:E4').values=[['Cube size','Model','MAE [mm]','RMSE [mm]','R²']];
 sh.getRange('A5:E13').values=r.map(x=>[x[1]+' mm',modelNames[x[2]],`${x[4].toFixed(2)} ± ${x[5].toFixed(2)}`,`${x[6].toFixed(2)} ± ${x[7].toFixed(2)}`,`${x[8].toFixed(3)} ± ${x[9].toFixed(3)}`]);
 sh.getRange('A15').values=[['Source: '+data.sources[p][1]]];
 sh.getRange('A16').values=[['Models trained separately. SD across trials. D1 set: 69 live + 12 replay trials; Song set: 81 trials.']];
 sh.getRange('A1:E16').format.font.name='Arial';sh.getRange('A1:E16').format.font.size=11;
 sh.getRange('A1').format.font.bold=true;sh.getRange('A1').format.font.size=16;
 sh.getRange('A4:E4').format.fill='#102D45';sh.getRange('A4:E4').format.font.color='#FFFFFF';sh.getRange('A4:E4').format.font.bold=true;
 sh.getRange('A4:E13').format.rowHeight=30;sh.getRange('A4:E13').format.verticalAlignment='center';
 sh.getRange('A:A').format.columnWidth=14;sh.getRange('B:B').format.columnWidth=30;sh.getRange('C:E').format.columnWidth=22;
 for(let row=5;row<=13;row++)if(Math.floor((row-5)/3)%2===0)sh.getRange(`A${row}:E${row}`).format.fill='#EDF3F7';
 sh.getRange('A2:E2').merge();sh.getRange('A2').format.wrapText=true;sh.getRange('A2').format.rowHeight=34;
 for(const row of [15,16]){sh.getRange(`A${row}:E${row}`).merge();sh.getRange(`A${row}`).format.wrapText=true;sh.getRange(`A${row}`).format.rowHeight=45;sh.getRange(`A${row}`).format.font.size=10;}
}
const sh=wb.worksheets.add('Numeric values');sh.showGridLines=false;
sh.getRange('A1:J1').values=[['Participant','Cube size [mm]','Model','n trials','MAE mean [mm]','MAE SD [mm]','RMSE mean [mm]','RMSE SD [mm]','R² mean','R² SD']];
sh.getRange('A2:J19').values=data.rows;sh.getRange('A1:J19').format.font.name='Arial';sh.getRange('A1:J19').format.font.size=11;
sh.getRange('A1:J1').format.fill='#102D45';sh.getRange('A1:J1').format.font.color='#FFFFFF';sh.getRange('A1:J1').format.font.bold=true;
sh.getRange('A:A').format.columnWidth=25;sh.getRange('B:D').format.columnWidth=16;sh.getRange('E:J').format.columnWidth=20;
sh.getRange('E2:H19').setNumberFormat('0.00');sh.getRange('I2:J19').setNumberFormat('0.000');sh.getRange('A1:J19').format.rowHeight=25;
wb.recalculate();
console.log((await wb.inspect({kind:'table',range:"'Numeric values'!A1:J4",include:'values',tableMaxRows:4,tableMaxCols:10})).ndjson);
for(const name of ['Combined summary','Participant 1 - D1','Participant 2 - Song','Numeric values']){
 const blob=await wb.render({sheetName:name,range:name==='Numeric values'?'A1:J19':name==='Combined summary'?'A1:F15':'A1:E16',scale:1,format:'png'});
 await fs.writeFile(dir+'/'+name.replaceAll(' ','_')+'.png',new Uint8Array(await blob.arrayBuffer()));
}
await (await SpreadsheetFile.exportXlsx(wb)).save(dir+'/Two_Participants_Realtime_By_Cube_Size.xlsx');
console.log('EXPORTED');

