// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


const set = (words: string): ReadonlySet<string> => new Set(words.split(/\s+/).filter(Boolean));

export const SPEECH_VERBS = set(`
  said says say asked asks ask replied replies answered answers whispered whispers muttered mutters shouted shouts
  cried cries called calls yelled yells grumbled grumbles murmured murmurs added adds continued continues agreed
  agrees admitted admits announced announces began begins begged begs bellowed breathed chuckled chuckles laughed
  laughs giggled sighed sighs snapped snaps growled growls hissed hisses groaned groans moaned sobbed gasped gasps
  exclaimed exclaims explained explains insisted insists interrupted interrupts joked mumbled mumbles offered offers
  ordered orders pleaded promised promises protested protests reminded reminds repeated repeats roared roars
  screamed screams shrieked snarled sneered stammered stuttered suggested suggests teased told tells urged warned
  warns wondered wonders commented remarked observed noted declared demanded concluded confessed corrected drawled
  echoed finished croaked coughed barked boomed chimed chirped complained complains conceded crooned purred quipped
  rasped retorted sang sniffed snorted squeaked thought thinks tried ventured volunteered wailed whined wheezed
  yawned lied prayed hollered inquired enquired objected opined persisted pressed proposed queried reasoned recited
  responded responds stated taunted threatened guessed greeted decided went goes smiled grinned nodded shrugged
  dijo preguntó respondió contestó gritó susurró murmuró exclamó añadió dice pregunta
  dit demanda répondit murmura cria ajouta répliqua chuchota s'écria s'exclama
  lança soupira reprit hurla souffla expliqua déclara
  sagte fragte antwortete rief flüsterte murmelte erwiderte meinte
  disse chiese rispose esclamò sussurrò perguntou respondeu gritou
  zei vroeg antwoordde riep fluisterde
  sa sade frågade svarade viskade ropade sagde spurgte svarede
  сказал сказала спросил спросила ответил ответила крикнул крикнула прошептал прошептала
  powiedział powiedziała zapytał zapytała spytał spytała odpowiedział odpowiedziała odparł odparła odrzekł odrzekła
  rzekł rzekła krzyknął krzyknęła zawołał zawołała szepnął szepnęła mruknął mruknęła dodał dodała westchnął westchnęła
  stwierdził stwierdziła
`);

export const LOOSE_VERBS = set(
  "smiled grinned nodded shrugged went goes began begins tried finished pressed ordered called calls thought thinks decided sang read",
);

export const TITLES: Readonly<Record<string, "f" | "m" | null>> = {
  mr: "m",
  mister: "m",
  sir: "m",
  lord: "m",
  uncle: "m",
  father: "m",
  king: "m",
  prince: "m",
  brother: "m",
  grandpa: "m",
  mrs: "f",
  ms: "f",
  miss: "f",
  lady: "f",
  madam: "f",
  madame: "f",
  aunt: "f",
  auntie: "f",
  mother: "f",
  queen: "f",
  princess: "f",
  sister: "f",
  grandma: "f",
  dame: "f",
  herr: "m",
  frau: "f",
  señor: "m",
  señora: "f",
  monsieur: "m",
  mademoiselle: "f",
  dr: null,
  doctor: null,
  prof: null,
  professor: null,
  captain: null,
  capt: null,
  sergeant: null,
  officer: null,
  inspector: null,
  detective: null,
  colonel: null,
  major: null,
  general: null,
  judge: null,
  old: null,
  young: null,
  little: null,
  big: null,
  poor: null,
  saint: null,
  st: null,
  president: null,
  nurse: null,
};

export const DETERMINERS = set(
  "the a an his her my their our your this that el la los las un una le les der die das ein eine il lo o os as de het een",
);
export const PRONOUNS: Readonly<Record<string, "f" | "m" | "me" | "them">> = {
  he: "m",
  she: "f",
  they: "them",
  i: "me",
  we: "them",
  it: "them",
  you: "them",
  él: "m",
  ella: "f",
  il: "m",
  elle: "f",
  er: "m",
  sie: "f",
  hij: "m",
  zij: "f",
  ze: "f",
  он: "m",
  она: "f",
};
export const NOBODY = set(
  "someone somebody everyone everybody nobody anyone voice voices one both another others all men women people crowd chorus stranger",
);
export const THINGS = set(
  "sign note letter label clock door book page screen poster radio map paper message email phone card title headline article report",
);
export const HE = set("he him his himself");
export const SHE = set("she her hers herself");

export const WOMEN = set(`
  ada agnes alice amelia amy ana andrea angela anita anna anne annie audrey ava barbara bea beatrice bella beth betty
  bridget camille cara carla carmen carol caroline catherine celia charlotte chloe clara claire daisy daphne diana dora
  dorothy edith elena eleanor eliza elizabeth ella ellen eloise elsa emily emma esther eva eve evelyn fatima fiona flora
  florence frances freya gemma georgia gina grace greta hannah harriet hazel heidi helen holly ida imogen ines ingrid
  irene iris isabel isabella isla ivy jane janet jasmine jean jenny jess jessica jo joan joanna josephine joy judith
  julia juliet june karen kate katherine katie kitty lara laura lea leah lena lily linda lisa lola lotte louise lucia
  lucy luna lydia mabel madeleine maggie maia maisie mara margaret marguerite maria marianne marie marta martha mary
  matilda maya megan mia mina miranda miriam molly nadia nancy naomi natalie nell nina nora olga olive olivia pam pamela
  paula penny petra phoebe polly priya rachel rebecca rita robin rosa rose rosie ruby ruth sally sandra sara sarah
  sasha sofia sonia sophia sophie stella susan susanna sylvia tara tess tessa thea theresa tina ursula vera victoria
  violet wendy willa winnie yasmin yuki zara zoe
`);
export const MEN = set(`
  aaron abel adam adrian ahmed alan albert alec alex alfie alfred ali amir andre andrew andy anthony anton archie arthur
  ben benjamin bernard bill billy bob boris brian bruno carl carlos charles charlie chris christopher colin connor
  daniel danny dave david dennis derek diego dominic don douglas duncan ed eddie edgar edmund edward edwin eli elias
  elliot emil eric ernest ethan evan felix finn francis frank fred frederick gabriel gareth gary geoffrey george gerald
  gilbert giles graham greg gregory gus hank hans harold harry harvey hector henry herbert hugh hugo ian igor isaac ivan
  jack jacob jake james jamie jason jasper jeremy jerry jim jimmy joe joel john johnny jon jonah jonathan jorge jose
  joseph josh joshua juan julian karl keith ken kevin kurt lars laurence lawrence leo leon leonard lewis liam lloyd
  louis lucas luis luke magnus marco marcus mario mark martin matt matthew max michael miguel mike miles milo mohammed
  nathan ned neil nicholas nick nigel noah oliver omar oscar otto owen pablo patrick paul pedro percy pete peter phil
  philip pierre rafael ralph ravi raymond rex richard rob robert rodney roger roland ron rory ross roy rufus rupert ryan
  sam samuel sean sebastian seth sidney silas simon stan stanley stefan stephen steve steven stuart ted terry theo
  thomas tim timothy toby tom tomas tommy tony tristan tyler victor vincent vlad wallace walter warren wilfred will
  william winston xavier
`);
export const SHE_NOUNS = set(
  "woman girl lady wife daughter grandmother mother aunt queen witch nun waitress actress niece widow princess hostess mum mom grandma",
);
export const HE_NOUNS = set(
  "man boy gentleman husband son grandfather father uncle king wizard monk waiter actor nephew widower prince lad fellow dad grandpa fisherman postman policeman",
);

export const EASY_NAMES = set(`
  monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september
  october november december christmas easter english french german spanish italian dutch danish irish scottish welsh
  american british european african asian chinese japanese korean indian russian greek roman latin america england
  scotland ireland wales britain france germany spain italy europe africa asia australia canada china japan india russia
  mexico brazil egypt greece london paris rome berlin madrid york boston chicago texas california washington oxford
  cambridge dublin sydney god lord jesus bible internet mr mrs ms dr sir madam captain doctor professor king queen prince
  princess mother father mum mom dad grandma grandpa granny uncle aunt i ok okay tv north south east west earth mars moon
  sun river lake mount street road avenue saint old new great little big young chapter part book narrator monsieur madame
`);
export const EASY_CAPS = set(
  "ok tv us uk usa eu un id pc cd dvd diy nasa bbc cnn am pm fm vip atm gps led pdf wifi sos fbi cia ceo",
);

export const NOT_NAMES = set(`
  the a an and but or so then now when while if as at in on of to for from by with after before still yet not no yes
  there here this that these those it its he she they we you i his her their our my your what who where why how which
  one two three all both each every some any many few most finally again later soon suddenly slowly quietly perhaps
  maybe once outside inside behind above below across along around under over only even just also because until since
  though although however meanwhile instead nothing something everything everyone someone nobody somebody anyone good
  hello hi hey oh ah well okay ok please thanks thank sorry go come look wait stop let get
  don't didn't can't won't couldn't wouldn't it's that's there's what's he's she's i'm i'll i've i'd you're we're they're
  let's isn't wasn't doesn't aren't
`);

export const NOT_LABELS = set(`
  note notes warning tip tips example examples summary question answer step contents source sources date time place
  title author subject re ps nb todo important remember ingredients method location address email phone http https
  chapter part scene act cast characters setting topic agenda conclusion introduction int ext cut fade
  注意 提示 备注 備註 注 例 例如 例子 时间 時間 日期 日時 地点 地點 場所 标题 標題 作者 来源 來源 总结 總結 结论 結論 步骤 步驟
  问题 問題 答案 重点 重點 目的 材料 他 她 它 他们 她们 我 你 メモ 参考 參考 補足 概要 目次 手順 ヒント まとめ ポイント 備考
  참고 주의 메모 예 예시 날짜 시간 장소 제목 요약 결론 질문 답변
  ملاحظة مثال تنبيه الوقت التاريخ المكان العنوان الخلاصة قال قالت سأل سألت أجاب أجابت
  رد ردت أضاف أضافت همس همست صاح صاحت
  הערה דוגמה שעה תאריך מקום כותרת סיכום אמר אמרה שאל שאלה ענה ענתה
  השיב השיבה הוסיף הוסיפה לחש לחשה צעק צעקה
  नोट उदाहरण समय तारीख स्थान शीर्षक सारांश कहा पूछा बोला बोली
`);
