// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { TRANSLATE_LANGUAGES } from "./languages.ts";

const SAMPLE_CHARS = 2000;

const SINGLE_SCRIPT: readonly [RegExp, string][] = [
  [/\p{Script=Hangul}/gu, "ko"],
  [/\p{Script=Thai}/gu, "th"],
  [/\p{Script=Khmer}/gu, "km"],
  [/\p{Script=Myanmar}/gu, "my"],
  [/\p{Script=Tibetan}/gu, "bo"],
  [/\p{Script=Hebrew}/gu, "he"],
  [/\p{Script=Bengali}/gu, "bn"],
  [/\p{Script=Tamil}/gu, "ta"],
  [/\p{Script=Telugu}/gu, "te"],
  [/\p{Script=Gujarati}/gu, "gu"],
  // Letters only: Ethiopic digits and punctuation also turn up beside other scripts.
  [/(?=\p{L})\p{Script=Ethiopic}/gu, "am"],
];

const count = (text: string, pattern: RegExp) =>
  text.match(pattern)?.length ?? 0;
const countOf = (text: string, chars: string) =>
  count(text, new RegExp(`[${chars}]`, "gu"));
const tokensOf = (text: string) =>
  text.split(/[^\p{L}\p{M}]+/u).filter(Boolean);
const hits = (tokens: readonly string[], known: ReadonlySet<string>) =>
  tokens.filter((token) => known.has(token)).length;
const words = (list: string): ReadonlySet<string> =>
  new Set(list.normalize("NFC").split(" "));

function clearWinner(
  scores: readonly [string, number][],
  closeOk?: (a: string, b: string) => boolean,
): string | null {
  const [best, second] = [...scores].sort((a, b) => b[1] - a[1]);
  if (!best || best[1] < 2) return null;
  if (!second || best[1] >= second[1] * 1.5) return best[0];
  return closeOk?.(best[0], second[0]) && best[1] > second[1] ? best[0] : null;
}

// SIMPLIFIED and TRADITIONAL pair up character by character, in order.
const SIMPLIFIED =
  "这个们说来时国会对为发学过还没么吗见让经关东车门长问间开电话语书写买卖头气样亲爱听觉现应该种实点从无机进动业产员万与区处将并体华军网线级认识论设计证记议农场报声类务达运选际传统济战权历观两难题风飞马鱼鸟龙医药钱银铁错乐";
const TRADITIONAL =
  "這個們說來時國會對為發學過還沒麼嗎見讓經關東車門長問間開電話語書寫買賣頭氣樣親愛聽覺現應該種實點從無機進動業產員萬與區處將並體華軍網線級認識論設計證記議農場報聲類務達運選際傳統濟戰權歷觀兩難題風飛馬魚鳥龍醫藥錢銀鐵錯樂";

function chinese(text: string): string | null {
  if (countOf(text, "嘅咗唔冇佢哋嚟啲喺嘢嗰") > 0) return "yue";
  const traditional = countOf(text, TRADITIONAL);
  const simplified = countOf(text, SIMPLIFIED);
  if (traditional === simplified) return null;
  return traditional > simplified ? "zh-Hant" : "zh";
}

function arabicScript(text: string): string | null {
  if (countOf(text, "ېۆۈۇۋە") > 0) return "ug";
  if (countOf(text, "ےٹڈڑںہ") > 0) return "ur";
  const persian = countOf(text, "پچژگیک");
  const arabic = countOf(text, "يكة");
  if (persian === arabic) return null;
  return persian > arabic ? "fa" : "ar";
}

const UKRAINIAN = words("що та це він вона як де дякую добре так від для");
const RUSSIAN = words("что это как где он она и спасибо хорошо да от для");
const MONGOLIAN = words("нь юм бол энэ вэ болон байна байгаа гэж юу бид тэр");

// Words Russian and Ukrainian do not write; SOUTH_SLAVIC has the ones they share.
const BULGARIAN = words(
  "е са се си съм че това този тази тези които която който няма има имаш тя ние вие аз му го ги беше бъде мога какво къде кога защо защото още също към със във през повече всички всеки трябва искам благодаря",
);
const SERBIAN = words(
  "је се си су није што шта али који која које ово ће бити био била смо сте сви још има овде колико желим желиш жели бих када зашто јер хвала",
);
const MACEDONIAN = words(
  "е се си сум што кој која кои ова тоа ќе беше сме сте тој таа тие сè уште има кога каде зошто дека го ги му ја",
);
const SOUTH_SLAVIC = words(
  "и да не на за од от с у или как како ми ти би може ще ли той много сам во со нема он она где",
);

/** Zero without a letter or word of its own. */
function southSlavic(
  tokens: readonly string[],
  letters: number,
  own: ReadonlySet<string>,
): number {
  const found = letters + hits(tokens, own);
  return found > 0 ? found + hits(tokens, SOUTH_SLAVIC) : 0;
}

function cyrillic(text: string): string | null {
  if (countOf(text, "әғқңұһ") > 0) return "kk";
  // Kazakh and Mongolian share ө and ү; only Kazakh has і.
  if (countOf(text, "өү") > 0) return countOf(text, "і") > 0 ? "kk" : "mn";
  const tokens = tokensOf(text);
  if (hits(tokens, MONGOLIAN) > hits(tokens, RUSSIAN)) return "mn";
  const ukrainian = countOf(text, "іїєґ") + hits(tokens, UKRAINIAN);
  // Russian writes ъ only before е ё ю я.
  const russian =
    countOf(text, "ыё") + count(text, /ъ(?=[еёюя])/gu) + hits(tokens, RUSSIAN);
  const scores: [string, number][] = [
    ["uk", ukrainian],
    ["ru", russian],
    ["bg", southSlavic(tokens, count(text, /ъ(?![еёюя])/gu), BULGARIAN)],
    ["sr", southSlavic(tokens, countOf(text, "јљњџђћ"), SERBIAN)],
  ];
  const [best, second] = scores.sort((a, b) => b[1] - a[1]);
  if (best[1] === second[1]) return null;
  // Macedonian is not offered, so it is not read as Bulgarian or Serbian either.
  return (best[0] === "bg" || best[0] === "sr") &&
    southSlavic(tokens, countOf(text, "јљњџѓќѕ"), MACEDONIAN) > best[1]
    ? null
    : best[0];
}

const HINDI = words("है हैं और नहीं में था थे थी यह के का को से ने भी इस");
const MARATHI = words(
  "आहे आहेत आणि नाही मध्ये होते होता होती पण व या केले असे त्यांनी म्हणून आले",
);

function devanagari(text: string): string | null {
  const tokens = tokensOf(text);
  const marathi =
    hits(tokens, MARATHI) + countOf(text, "ळ") + text.split("च्या").length - 1;
  const hindi = hits(tokens, HINDI);
  if (marathi === hindi) return null;
  return marathi > hindi ? "mr" : "hi";
}

// Per language: function words, unique letters, optional word shape.
const LATIN: Record<string, [ReadonlySet<string>, string, RegExp?]> = {
  en: [
    words(
      "the and is are of to in it you that this for was with have not what my your be do can will at on we they he she a an from by or as which their has had were but hello thanks please",
    ),
    "",
  ],
  de: [
    words(
      "der die das und ist nicht ich sie es ein eine zu mit den auf wir du sind auch wie was dem von sich als im des dass für oder werden um wurde einer einem nach aus er über wenn einen bei wird haben können bitte hallo danke ja",
    ),
    "äß",
  ],
  nl: [
    words(
      "de het een en van is niet ik dat je op te zijn met voor wat maar er ook wij jij hoe die om of als ze door aan worden naar deze werd bij kunnen uit wordt dit hij heeft zich hebben dan tot veel dank jullie",
    ),
    "",
  ],
  es: [
    words(
      "el la los las de que y es en un una por con no para se del está muy pero como yo tú usted su al lo son sus más ser también este fue pueden entre sobre hola gracias qué cómo",
    ),
    "ñ¿¡",
  ],
  pt: [
    words(
      "o os as de que e é em um uma não do da para com está você muito mas como eu isso no na mais por ou são dos ao foi das ser sua seu ele pode à também foram tem até olá obrigado obrigada",
    ),
    "ãõ",
  ],
  fr: [
    words(
      "le la les de et est un une des je que pas en du il vous ce ne pour suis sont avec mais nous à dans qui plus sur au par ou été ont se être aux peut c l d qu bonjour merci oui",
    ),
    "œêîûùë",
  ],
  it: [
    words(
      "il la di che e è un una non per sono con del della mi lo gli ho io ma come questo molto i le si più ha da nel al dei delle essere alla anche se cui nella stato dal hanno tra sul ciao grazie",
    ),
    "",
  ],
  ro: [
    words(
      "și este nu în că să se pe cu din mai sunt care pentru am ai are fost dar ce cum eu tu el ea noi voi lui lor ne vă îmi mă te foarte acest această sau prin după fi va vor fără când unde bine mulțumesc bună o a la de un",
    ),
    "ășțţ",
  ],
  tr: [
    words(
      "bir ve bu da de için ne ile çok değil ben mi var olarak sen biz ama gibi daha en veya olan büyük ancak ya her diğer sonra şekilde bazı genellikle kadar tarafından hem ilk iyi yeni merhaba teşekkür",
    ),
    "ğşı",
  ],
  pl: [
    words(
      "i w z na się nie to jest że do co jak ale tak jestem mnie czy jego są od po przez lub dla oraz jako dzień dobry dziękuję",
    ),
    "łąęśźżń",
  ],
  cs: [
    words(
      "a je se na v to že s z do jsem není co jak ale tak jsou jsme mám kde si chci by být pro od po jako nebo také děkuji ahoj",
    ),
    "řěůčšžý",
  ],
  id: [
    words(
      "yang dan di ini itu dengan untuk tidak ada saya dari akan pada anda atau ke dalam lebih mereka adalah orang tahun oleh telah banyak sebagai seperti bisa kamu karena mau saja bahwa memiliki",
    ),
    "",
  ],
  ms: [
    words(
      "yang dan di ini itu dengan untuk tidak ada saya dari akan pada anda atau ke dalam lebih mereka adalah orang tahun oleh telah banyak sebagai seperti boleh awak kerana mahu sahaja bahawa mempunyai daripada ialah tak",
    ),
    "",
  ],
  tl: [
    words(
      "ang ng mga sa na ay hindi ko ako ka mo siya ito at kung lang po namin para may kanyang salamat kumusta",
    ),
    "",
  ],
  hmn: [
    words(
      "kuv koj nws peb nej lawv yog muaj tsis tau yuav xav nyob mus ua hais pom paub kawm thiab rau hauv txog lub tus cov tias vim zoo tsaug ntau lus hmoob neeg hnub tsev chaw qhov twg cas ntawm ntawd ib kev nrog puas thaum yeej kom tom qab ces yam txhua lawm sib tshiab",
    ),
    "",
  ],
  sw: [
    words(
      "na ya wa kwa ni za katika kuwa cha vya hii hiyo huo hizo pia lakini kama au ili kwamba sana tu bado kila wote yote zote mimi wewe yeye sisi ninyi wao yangu yako yake yetu yenu yao wangu wako wake zao langu lako lake nini gani wapi lini vipi nani je hapa kutoka hadi mpaka baada kabla kuna hakuna ndiyo hapana habari asante karibu sasa leo kesho jana mtu watu siku zaidi bila pamoja juu chini ndani nje kati hivyo yoyote",
    ),
    "",
    /^(?:ni|tu|wa|m|ki|vi)(?:na|li|ta|me)[a-z]{2,}a$/,
  ],
  ha: [
    words(
      "da kuma cikin daga wannan waɗannan amma domin saboda shi ita mu ku sun za ne ce duk kowa yi ko ga wani wata wasu akwai babu haka kamar sai tun har bayan kafin yanzu gobe jiya yau mutane mutum abin inda lokacin zuwa game kan wajen sannu nagode godiya barka lafiya yaya suna yana tana muna kuna sosai kawai dai ba ya na a ta ina zai aka ake yan kowane kowace",
    ),
    "ɓɗƙƴ",
  ],
  yo: [
    words(
      "ni ti si àti ó wọ́n mo kí ní láti fún pẹ̀lú gbogbo ṣùgbọ́n nítorí tàbí jẹ́ kò yìí náà rẹ̀ mi wa wọn sì bí ń yóò máa kan ọ̀kan ènìyàn ẹni lórí sí inú èyí kankan ẹ dupẹ pupọ ọjọ",
    ),
    "ẹṣ",
  ],
  ig: [
    words(
      "na nke ya ka ha m ị ọ anyị unu ndị niile nile bụ dị nwere maka site ma mana ebe mgbe gị onye ihe bụla ga ike ikike ụfọdụ ahụ kwa nwee",
    ),
    "ịụṅ",
  ],
  zu: [
    words(
      "futhi ukuthi kodwa ngoba uma noma kakhulu lapho khona kanye yonke wonke bonke zonke konke lokho lokhu leli lesi labo lezi kule kulo kuze ngakho nje kahle manje namuhla yebo mina wena yena thina nina bona yini kanjani unjani ngubani sawubona ngiyabonga abantu umuntu izinto ukuba ngokuthi ngaphandle phakathi ngaphansi ngaphezu ukuze kwa akukho lami lakho lakhe wami yami sami bami zami",
    ),
    "",
    /^(?:ngi|nge|ngo|uku|oku|kwe|ezi|isi|izi|umu|ubu)[a-z]{3,}$/,
  ],
  af: [
    words(
      "het en van is dat op te met wat maar ook hoe die om of aan uit dit tot nie ek jy hy sy hulle julle vir baie sal mekaar hul sê hoekom mense dankie asseblief hom sodat elkeen kry dis hierdie daardie moenie gewees geword",
    ),
    "",
  ],
  so: [
    words(
      "iyo ee ka ku u la ay waa oo ah ayaa wax waxaa waxay wuxuu kale kasta ama haddii laakiin sida markii inuu inay inaan aan uu loo lagu laga si dad dadka qof qofka kuwa mid hal aad badan wanaagsan maanta berri halkan halkaas sidee maxaa xagee haa maya nabad iska isku ugu dhammaan ahaan leh jira mahadsanid waxaan waxaad ayuu ayay ayaan iyada isaga anigu adiga waan",
    ),
    "",
    /^(?=[a-z]*aa)[a-z]*(?:x|q|dh)[a-z]*$/,
  ],
};

// Scored only beside ẹ ị ọ ụ, which Vietnamese shares with Yoruba and Igbo.
const VIETNAMESE = words(
  "tôi bạn anh chị em mẹ bố họ chúng ta mình nó bị gọi có không là và của các những một được này đó cho với để đã sẽ đang rất ngày hôm nay mai đi về làm biết muốn thì mà nhưng nhà người",
);

// Words of the NEEDS_OWN languages that other languages also write.
const ELSEWHERE = words(
  "am nu mai ai din fi vor tu cum are te ea va care unde pe cu bine noi voi lui tau ua pom lub cov zoo cas tom ces na ya ni za cha au tu je da shi mu ku sun ne ce yi ko ga har bayan game kan dai ba a ta aka ti si mo mi ka ha m maka site ma mana uma ee u la ay ah uu mid hal badan",
);

// Chat-only languages and Romanian need a word only they write, or their letters or word shape.
const NEEDS_OWN = new Set([
  "ro",
  ...TRANSLATE_LANGUAGES.filter((language) => language.chatOnly).map(
    (language) => language.code,
  ),
]);
const SHARED_WORDS = new Set(
  Object.entries(LATIN)
    .filter(([code]) => !NEEDS_OWN.has(code))
    .flatMap(([, [known]]) => [...known]),
);

const CLOSE = [new Set(["id", "ms"]), new Set(["nl", "af"])];

function latin(text: string): string | null {
  // Portuguese and French also write â ê ô, so those count only beside ẹ ị ọ ụ.
  const dotBelow = countOf(text, "ẹịọụ");
  const unshared = count(text, /(?![ẹịọụ])[ơưđạ-ỹ]/gu);
  const vietnamese =
    unshared +
    // Romanian also writes ă.
    (unshared + dotBelow > 0 ? countOf(text, "ă") : 0) +
    count(text, /[ẹịọụ](?:ch|c|ng|nh|p|t)(?![\p{L}\p{M}])/gu) +
    (dotBelow > 0 ? countOf(text, "âêô") : 0);
  if (vietnamese > 0 && vietnamese + dotBelow >= 2) return "vi";
  const tokens = tokensOf(text);
  const viWords = dotBelow > 0 ? hits(tokens, VIETNAMESE) : 0;
  return clearWinner(
    [
      ...Object.entries(LATIN).map(
        ([code, [known, letters, shape]]): [string, number] => {
          const marks =
            (letters ? countOf(text, letters) : 0) +
            (shape ? tokens.filter((token) => shape.test(token)).length : 0);
          const own =
            !NEEDS_OWN.has(code) ||
            marks > 0 ||
            tokens.some(
              (token) =>
                known.has(token) &&
                !SHARED_WORDS.has(token) &&
                !ELSEWHERE.has(token),
            );
          return [code, own ? hits(tokens, known) + marks : 0];
        },
      ),
      ["vi", viWords > 0 ? viWords + dotBelow : 0],
    ],
    (a, b) => CLOSE.some((pair) => pair.has(a) && pair.has(b)),
  );
}

export function detectTranslateLanguage(text: string): string | null {
  const sample = text
    .slice(0, SAMPLE_CHARS)
    .normalize("NFC")
    .replace(/https?:\/\/\S+/gi, " ")
    .toLowerCase();
  // Count marks too: script patterns match Devanagari vowel signs.
  const letters = count(sample, /[\p{L}\p{M}]/gu);
  if (letters < 2) return null;
  const dominant = (pattern: RegExp) => count(sample, pattern) >= letters * 0.6;

  for (const [pattern, code] of SINGLE_SCRIPT) {
    if (dominant(pattern)) return code;
  }
  if (dominant(/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/gu)) {
    return /[\p{Script=Hiragana}\p{Script=Katakana}]/u.test(sample)
      ? "ja"
      : chinese(sample);
  }
  if (dominant(/\p{Script=Arabic}/gu)) return arabicScript(sample);
  if (dominant(/\p{Script=Cyrillic}/gu)) return cyrillic(sample);
  if (dominant(/\p{Script=Devanagari}/gu)) return devanagari(sample);
  if (dominant(/\p{Script=Latin}/gu)) return latin(sample);
  return null;
}
