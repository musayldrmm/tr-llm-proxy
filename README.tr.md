# tr-llm-proxy

[English](README.md) · **Türkçe**

Yerel bir LLM ile **Türkçe** konuşmanı sağlayan küçük bir yerel proxy — model ise işi
asıl **İngilizce** yapar; birçok küçük açık model İngilizcede belirgin biçimde daha iyi
çalışır.

```
senin ajanın  ──►  tr-llm-proxy (:8090)  ──►  model sunucun (:8080, OpenAI API)
                   girişte  TR → EN
                   çıkışta  EN → TR (kod aynen korunur)
```

- Sen Türkçe yazarsın. Mesajın, model görmeden önce İngilizceye çevrilir.
- Model İngilizce cevap verir. Cevap, ajanına gösterilmeden önce Türkçeye çevrilir —
  ama **kod blokları, satır içi kod, komutlar, bayraklar, dosya yolları, URL'ler,
  sayılar ve `SABİTLER` modelin yazdığı gibi aynen bırakılır**; yani projendeki hiçbir
  şey çeviri yüzünden bozulmaz.
- Çeviri **CPU'da** çalışır (CTranslate2 + NLLB-200). GPU'na, modelinin VRAM'ine,
  hızına veya bağlam uzunluğuna dokunmaz.

İki API ön yüzü konuşur, böylece neredeyse her ajan değişmeden çalışır:

| Ön yüz | Uç nokta | Çalıştığı araçlar |
| --- | --- | --- |
| OpenAI | `POST /v1/chat/completions` | Goose, OpenCode, Cline, aider, Continue, … |
| Anthropic | `POST /v1/messages` | Claude Code |

Model sunucunun sadece **OpenAI** API'si konuşması yeterli (llama.cpp `llama-server`,
vLLM, LM Studio, Ollama, …). Claude Code için proxy, Anthropic ⇄ OpenAI dönüşümünü
senin yerine yapar.

> **Yön:** bu sürüm yalnızca Türkçe ⇄ İngilizce. Dil çifti `SRC_LANG` / `TGT_LANG`
> (NLLB kodları) ile ayarlanır; `mt.py` içindeki Türkçe algılama Türkçeye göre ayarlıdır.

## Kurulum

Python 3.9+ ve çeviri modeli için ~2.5 GB disk gerekir.

```bash
git clone https://github.com/USER/tr-llm-proxy.git
cd tr-llm-proxy
./scripts/setup.sh          # venv + bağımlılıklar + NLLB-600M modelini ./models içine indirir
```

## Çalıştırma

`UPSTREAM`'i çalışan OpenAI uyumlu model sunucuna yönlendir, sonra proxy'yi başlat:

```bash
UPSTREAM=http://127.0.0.1:8080 PROXY_PORT=8090 ./scripts/start.sh
```

Başlarken modeli yükler ve `translation proxy ready` yazar.

## Ajanını proxy'ye yönlendir

**Goose / OpenCode / Cline / aider / Continue** — modelin *base URL*'ini proxy'ye ver:

```
http://127.0.0.1:8090/v1
```

**Claude Code** — proxy'yi Anthropic uç noktası olarak göster:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8090
export ANTHROPIC_API_KEY=dummy        # boş olmayan herhangi bir değer; yerel sunucun yok sayar
claude
```

## Ayarlar

| Değişken | Varsayılan | Anlamı |
| --- | --- | --- |
| `UPSTREAM` | `http://127.0.0.1:8080` | Model sunucunun OpenAI uyumlu base URL'i |
| `PROXY_PORT` | `8090` | Proxy'nin dinlediği port |
| `NLLB_DIR` | `./models/nllb-600M-ct2` | CTranslate2 çeviri modeli klasörü |
| `SRC_LANG` | `tur_Latn` | Senin dilin (NLLB kodu) |
| `TGT_LANG` | `eng_Latn` | Modelin dili (NLLB kodu) |
| `NLLB_THREADS` | `6` | Çeviri için CPU iş parçacığı sayısı |

## Kod nasıl korunur

Dönüş yolunda (EN → TR) proxy şunları asla çevirmez:

- kod blokları (```` ``` ````) ve satır içi `` `kod` ``
- kabuk bayrakları (`--verbose`, `-rf`), dosya yolları (`/home/...`, `./src/x`), dosya
  adları (`stats.py`, `config.json`), URL'ler ve `BÜYÜK_HARF` sabitleri
- sayılar ve sürüm dizeleri

Her korunan bölüm maskelenir, çevresindeki metin cümle cümle çevrilir, sonra bölümler
aynen geri konur. Girişte yazılan İngilizce veya kod algılanıp çevrilmeden geçirilir.

## Sınırlamalar

- **Düşünen modeller + `max_tokens`.** "Thinking" bir modelde, çok küçük bir `max_tokens`
  tamamen düşünmede harcanıp cevabı boş bırakabilir. Gerçekçi bir bütçe ver (Claude Code
  zaten verir). Bu bir çeviri sorunu değildir.
- **Tool calling (Claude Code).** Anthropic ⇄ OpenAI dönüşümü metni, sistem istemini,
  streaming'i ve araç çağrılarını kapsar; araç *argümanları* (olması gerektiği gibi)
  çevrilmeden geçirilir. Çok sıra dışı içerik blokları "elden geldiğince" desteklenir.
- **Dar jargon.** NLLB genel bir çevirmen; nadir teknik terimler (örn. sertifika
  "pinning") gevşek çevrilebilir. Kod asla etkilenmez, sadece düz metin.
- Çeviri CPU'da gecikme ekler — uzun bir cevap için birkaç saniye.

## Lisans

Kod: **MIT** (bkz. [LICENSE](LICENSE)).

Çeviri modeli bu depoya **dahil değildir** ve depo tarafından **dağıtılmaz** —
`scripts/download-model.sh` modeli [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M)
kendi orijinal kaynağından indirir. **NLLB-200, CC-BY-NC 4.0 (ticari olmayan) lisanslıdır.**
Bu proxy'yi o modelle kişisel ve araştırma amaçlı kullanmak sorun değildir; ticari kullanım
için lisansı buna izin veren bir çeviri modeli koy (`NLLB_DIR` / `SRC_LANG` / `TGT_LANG`'i
buna göre ayarla).
