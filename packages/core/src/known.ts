/**
 * Model types (the name under "architectures" in config.json) that the engine images know: `native` ones have
 * code of their own, `fallback` ones run through the Transformers library in the image. Read from the images
 * lmsysorg/sglang:v0.5.16-cu129 and vllm/vllm-openai:v0.32.0-cu129 on 2026-12-23; read them again when an image changes.
 */
import type { Engine } from "./types.js";

const words = (text: string) => new Set(text.trim().split(/\s+/));

export const KNOWN: Record<Exclude<Engine, "llamacpp">, { native: Set<string>; fallback: Set<string> }> = {
  sglang: {
    native: words(`
      AfmoeForCausalLM ApertusForCausalLM ArceeForCausalLM BaichuanForCausalLM BailingMoEForCausalLM BailingMoeForCausalLM
      BailingMoeForCausalLMNextN BailingMoeV2ForCausalLM BailingMoeV2_5ForCausalLM BertForSequenceClassification BertModel
      CLIPModel ChatGLMModel Cohere2ForCausalLM Cohere2MoeForCausalLM Cohere2VisionForConditionalGeneration CohereForCausalLM
      Contriever DFlashDraftModel DFlashLagunaForCausalLM DbrxForCausalLM DeciLMForCausalLM DeepseekForCausalLM
      DeepseekOCRForCausalLM DeepseekV2ForCausalLM DeepseekV32ForCausalLM DeepseekV3ForCausalLM DeepseekV3ForCausalLMNextN
      DeepseekV4ForCausalLM DeepseekV4ForCausalLMDSpark DeepseekV4ForCausalLMNextN DeepseekVL2ForCausalLM DotsOCRForCausalLM
      DotsVLMForCausalLM Eagle3DeepseekV2ForCausalLM Ernie4_5_ForCausalLM Ernie4_5_MoeForCausalLM Ernie4_5_MoeForCausalLMMTP
      Ernie4_5_VLMoeForConditionalGeneration Exaone4ForCausalLM ExaoneForCausalLM ExaoneMoEForCausalLM ExaoneMoEForCausalLMMTP
      FalconH1ForCausalLM GPT2LMHeadModel GPTBigCodeForCausalLM GPTJForCausalLM Gemma2ForCausalLM Gemma2ForSequenceClassification
      Gemma3ForCausalLM Gemma3ForConditionalGeneration Gemma3nForCausalLM Gemma3nForConditionalGeneration
      Gemma4AssistantForCausalLM Gemma4ForCausalLM Gemma4ForConditionalGeneration Gemma4UnifiedAssistantForCausalLM
      Gemma4UnifiedForConditionalGeneration GemmaForCausalLM Glm4ForCausalLM Glm4MoeForCausalLM Glm4MoeForCausalLMNextN
      Glm4MoeLiteForCausalLM Glm4MoeLiteForCausalLMNextN Glm4vForConditionalGeneration Glm4vMoeForConditionalGeneration
      GlmAsrForConditionalGeneration GlmImageForConditionalGeneration GlmMoeDsaForCausalLM GlmMoeDsaForCausalLMNextN
      GlmOcrForConditionalGeneration GlmOcrForConditionalGenerationNextN GptOssForCausalLM GraniteForCausalLM
      GraniteMoeForCausalLM GraniteMoeHybridForCausalLM Grok1ForCausalLM Grok1ModelForCausalLM HYV3ForCausalLM
      HYV3ForCausalLMNextN HrmTextForCausalLM HunYuanDenseV1ForCausalLM HunYuanMoEV1ForCausalLM IQuestCoderForCausalLM
      IQuestLoopCoderForCausalLM InklingForConditionalGeneration InklingForConditionalGenerationMTP InternLM2ForCausalLM
      InternLM2ForRewardModel InternLM3ForCausalLM InternS1ForConditionalGeneration InternS1ProForConditionalGeneration
      InternS2PreviewForConditionalGeneration InternVLChatModel JetNemotronForCausalLM JetVLMForConditionalGeneration
      KimiK25ForConditionalGeneration KimiLinearForCausalLM KimiVLForConditionalGeneration LLaDA2MoeModelLM LagunaForCausalLM
      Lfm2ForCausalLM Lfm2MoeForCausalLM Lfm2VlForConditionalGeneration LightOnOCRForConditionalGeneration Llama4ForCausalLM
      Llama4ForConditionalGeneration LlamaEmbeddingModel LlamaForCausalLM LlamaForCausalLMEagle LlamaForCausalLMEagle3
      LlamaForClassification LlamaForSequenceClassification LlamaForSequenceClassificationWithNormal_Weights
      LlavaForConditionalGeneration LlavaLlamaForCausalLM LlavaMistralForCausalLM LlavaQwenForCausalLM LlavaVidForCausalLM
      LocateAnythingForConditionalGeneration LongcatFlashForCausalLM LongcatFlashForCausalLMNextN MellumForCausalLM
      MiDashengLMModel MiMoForCausalLM MiMoMTP MiMoV2ASRForCausalLM MiMoV2FlashForCausalLM MiMoV2ForCausalLM MiMoV2MTP
      MindSporeForCausalLM MiniCPM3ForCausalLM MiniCPMForCausalLM MiniCPMO MiniCPMV MiniCPMV4_6ForConditionalGeneration
      MiniMaxM2ForCausalLM MiniMaxM3SparseForCausalLM MiniMaxM3SparseForConditionalGeneration Ministral3ForCausalLM
      Mistral3ForConditionalGeneration MistralForCausalLM MistralForCausalLMEagle MistralLarge3ForCausalLM
      MistralLarge3ForCausalLMEagle MistralModel MixtralForCausalLM MllamaForConditionalGeneration MossVLForConditionalGeneration
      MultiModalityCausalLM NVILAForConditionalGeneration NVILALiteForConditionalGeneration NemotronHForCausalLM
      NemotronHForCausalLMMTP NemotronHPuzzleForCausalLM NemotronH_Nano_Omni_Reasoning_V3 NemotronH_Nano_VL_V2 OPTForCausalLM
      Olmo2ForCausalLM OlmoForCausalLM OlmoeForCausalLM OrionForCausalLM POINTSV15ChatModel PaddleOCRVLForConditionalGeneration
      PersimmonForCausalLM Phi3ForCausalLM Phi3SmallForCausalLM Phi4MMForCausalLM PhiForCausalLM PhiMoEForCausalLM
      PixtralForConditionalGeneration PixtralVisionModel QWenLMHeadModel QuantMixtralForCausalLM
      Qwen2AudioForConditionalGeneration Qwen2ForCausalLM Qwen2ForCausalLMEagle Qwen2ForRewardModel Qwen2ForSequenceClassification
      Qwen2MoeForCausalLM Qwen2VLForConditionalGeneration Qwen2_5_VLForConditionalGeneration Qwen3ASRForConditionalGeneration
      Qwen3DSparkModel Qwen3ForCausalLM Qwen3ForRewardModel Qwen3ForSequenceClassification Qwen3MoeForCausalLM
      Qwen3MoeForCausalLMMTP Qwen3NextForCausalLM Qwen3NextForCausalLMMTP Qwen3OmniMoeForConditionalGeneration
      Qwen3VLForConditionalGeneration Qwen3VLMoeForConditionalGeneration Qwen3_5ForCausalLMMTP Qwen3_5ForConditionalGeneration
      Qwen3_5MoeForConditionalGeneration SDARForCausalLM SDARMoeForCausalLM Sarashina2VisionForCausalLM SarvamMLAForCausalLM
      SarvamMoEForCausalLM SolarForCausalLM StableLmForCausalLM Starcoder2ForCausalLM Step3VLForConditionalGeneration
      Step3p5ForCausalLM Step3p5MTP Step3p7ForConditionalGeneration StepVLForConditionalGeneration TeleFLMForCausalLM
      TorchNativeLlamaForCausalLM TorchNativePhi3ForCausalLM TransformersEmbeddingModel TransformersForCausalLM
      TransformersForSequenceClassification TransformersMoEEmbeddingModel TransformersMoEForCausalLM
      TransformersMoEForSequenceClassification TransformersMultiModalEmbeddingModel TransformersMultiModalForCausalLM
      TransformersMultiModalForSequenceClassification TransformersMultiModalMoEEmbeddingModel TransformersMultiModalMoEForCausalLM
      TransformersMultiModalMoEForSequenceClassification UnlimitedOCRForCausalLM VoxtralForConditionalGeneration
      WhisperForConditionalGeneration XLMRobertaForSequenceClassification XLMRobertaModel XverseForCausalLM XverseMoeForCausalLM
      YiVLForCausalLM ZayaForCausalLM
    `),
    fallback: words(`
      AriaForConditionalGeneration AriaTextForCausalLM AyaVisionForConditionalGeneration BambaForCausalLM BartForCausalLM
      BertGenerationDecoder BertLMHeadModel BigBirdForCausalLM BigBirdPegasusForCausalLM BioGptForCausalLM BitNetForCausalLM
      BlenderbotForCausalLM BlenderbotSmallForCausalLM Blip2ForConditionalGeneration BlipForConditionalGeneration BloomForCausalLM
      BltForCausalLM CTRLLMHeadModel CamembertForCausalLM ChameleonForConditionalGeneration CodeGenForCausalLM
      Cosmos3OmniForConditionalGeneration CpmAntForCausalLM CwmForCausalLM Data2VecTextForCausalLM
      DeepseekOcr2ForConditionalGeneration DeepseekVLForConditionalGeneration DeepseekVLHybridForConditionalGeneration
      DiffLlamaForCausalLM DiffusionGemmaForBlockDiffusion DogeForCausalLM Dots1ForCausalLM ElectraForCausalLM Emu3ForCausalLM
      Emu3ForConditionalGeneration Ernie4_5ForCausalLM ErnieForCausalLM EvollaForProteinText2Text
      Exaone4_5_ForConditionalGeneration ExaoneMoeForCausalLM FalconForCausalLM FalconMambaForCausalLM
      FastVlmForConditionalGeneration FlexOlmoForCausalLM Florence2ForConditionalGeneration FuyuForCausalLM GPTNeoForCausalLM
      GPTNeoXForCausalLM GPTNeoXJapaneseForCausalLM Gemma4UnifiedForCausalLM GitForCausalLM Glm46VForConditionalGeneration
      GlmForCausalLM GotOcr2ForConditionalGeneration Granite4VisionForConditionalGeneration GraniteMoeSharedForCausalLM
      GraniteSpeechForConditionalGeneration GraniteSpeechPlusForConditionalGeneration HeliumForCausalLM HyperCLOVAXForCausalLM
      Idefics2ForConditionalGeneration Idefics3ForConditionalGeneration IdeficsForVisionText2Text
      InstructBlipForConditionalGeneration InstructBlipVideoForConditionalGeneration InternVLForConditionalGeneration
      Jais2ForCausalLM JambaForCausalLM JanusForConditionalGeneration JetMoeForCausalLM Kosmos2ForConditionalGeneration
      Kosmos2_5ForConditionalGeneration KyutaiSpeechToTextForConditionalGeneration LightOnOcrForConditionalGeneration
      LlavaNextForConditionalGeneration LlavaNextVideoForConditionalGeneration LlavaOnevisionForConditionalGeneration
      MBartForCausalLM Mamba2ForCausalLM MambaForCausalLM MarianForCausalLM MegatronBertForCausalLM MiniMaxForCausalLM
      MiniMaxM3VLForCausalLM MinistralForCausalLM Mistral4ForCausalLM MllamaForCausalLM ModernBertDecoderForCausalLM
      MoshiForCausalLM MptForCausalLM MusicgenForCausalLM MusicgenMelodyForCausalLM MvpForCausalLM NanoChatForCausalLM
      NemotronForCausalLM Olmo3ForCausalLM OlmoHybridForCausalLM OpenAIGPTLMHeadModel Ovis2ForConditionalGeneration
      PI0ForConditionalGeneration PLBartForCausalLM PPFormulaNetForConditionalGeneration PaliGemmaForConditionalGeneration
      PegasusForCausalLM PerceptionLMForConditionalGeneration Phi4MultimodalForCausalLM PhimoeForCausalLM
      Pix2StructForConditionalGeneration ProphetNetForCausalLM QianfanOCRForConditionalGeneration
      Qwen2_5OmniForConditionalGeneration Qwen2_5OmniThinkerForConditionalGeneration Qwen3OmniMoeThinkerForConditionalGeneration
      Qwen3_5ForCausalLM Qwen3_5MoeForCausalLM RecurrentGemmaForCausalLM ReformerModelWithLMHead RemBertForCausalLM
      RoCBertForCausalLM RoFormerForCausalLM RobertaForCausalLM RobertaPreLayerNormForCausalLM RwkvForCausalLM SeedOssForCausalLM
      SmolLM3ForCausalLM SmolVLMForConditionalGeneration SolarOpenForCausalLM T5Gemma2ForConditionalGeneration TrOCRForCausalLM
      UdopForConditionalGeneration VaultGemmaForCausalLM VibeVoiceAsrForConditionalGeneration VideoLlama3ForConditionalGeneration
      VideoLlavaForConditionalGeneration VipLlavaForConditionalGeneration VisionEncoderDecoderModel
      VoxtralRealtimeForConditionalGeneration WhisperForCausalLM XGLMForCausalLM XLMRobertaForCausalLM XLMRobertaXLForCausalLM
      XLMWithLMHeadModel XLNetLMHeadModel XmodForCausalLM YoutuForCausalLM Zamba2ForCausalLM ZambaForCausalLM xLSTMForCausalLM
    `),
  },
  vllm: {
    native: words(`
      AXK1ForCausalLM AfmoeForCausalLM ApertusForCausalLM ArceeForCausalLM AriaForConditionalGeneration
      AudioFlamingo3ForConditionalGeneration BagelForConditionalGeneration BailingMoeForCausalLM BailingMoeV2ForCausalLM
      BailingMoeV2_5ForCausalLM BailingMoeV3ForCausalLM BailingMoeV3VLForConditionalGeneration BeeForConditionalGeneration
      BertForMaskedLM BertModel BertSpladeSparseEmbeddingModel BgeM3EmbeddingModel Blip2ForConditionalGeneration BloomForCausalLM
      CLIPModel ChatGLMForConditionalGeneration ChatGLMModel Cohere2ForCausalLM Cohere2MoeForCausalLM
      Cohere2VisionForConditionalGeneration CohereAsrForConditionalGeneration CohereCompassForConditionalGeneration
      CohereForCausalLM ColPaliForRetrieval Cosmos3EdgeForConditionalGeneration Cosmos3ForConditionalGeneration CwmForCausalLM
      DbrxForCausalLM DeciLMForCausalLM DeepseekForCausalLM DeepseekOCR2ForCausalLM DeepseekOCRForCausalLM DeepseekV2ForCausalLM
      DeepseekV32ForCausalLM DeepseekV3BidirectionalModel DeepseekV3ForCausalLM DeepseekV41ForCausalLM DeepseekV4ForCausalLM
      DeepseekV4ForConditionalGeneration DeepseekVLV2ForCausalLM DiffusionGemmaForBlockDiffusion Dots3NoteForCausalLM
      DotsOCRForCausalLM Eagle2_5_VLForConditionalGeneration EmbeddingGemma2Model Emu3ForConditionalGeneration Ernie4_5ForCausalLM
      Ernie4_5_MoeForCausalLM Ernie4_5_VLMoeForConditionalGeneration Exaone4ForCausalLM Exaone4_5_ForConditionalGeneration
      ExaoneForCausalLM ExaoneMoEForCausalLM ExaoneMoeForCausalLM FalconForCausalLM FalconH1ForCausalLM FalconMambaForCausalLM
      FireRedASR2ForConditionalGeneration FlexOlmoForCausalLM FunASRForConditionalGeneration FunAudioChatForConditionalGeneration
      GLM4VForCausalLM GPT2LMHeadModel GPTBigCodeForCausalLM GPTJForCausalLM GPTNeoXForCausalLM Gemma2ForCausalLM Gemma2Model
      Gemma3ForCausalLM Gemma3ForConditionalGeneration Gemma3TextModel Gemma3nForCausalLM Gemma3nForConditionalGeneration
      Gemma4ForCausalLM Gemma4ForConditionalGeneration Gemma4UnifiedForConditionalGeneration GemmaForCausalLM Glm4ForCausalLM
      Glm4MoeForCausalLM Glm4MoeLiteForCausalLM Glm4vForConditionalGeneration Glm4vMoeForConditionalGeneration Glm5NextForCausalLM
      Glm5NextForConditionalGeneration GlmAsrForConditionalGeneration GlmForCausalLM GlmMoeDsaForCausalLM
      GlmOcrForConditionalGeneration GptOssForCausalLM Granite4VisionForConditionalGeneration GraniteForCausalLM
      GraniteMoeForCausalLM GraniteMoeHybridForCausalLM GraniteMoeSWAForCausalLM GraniteMoeSharedForCausalLM GraniteSWAForCausalLM
      GraniteSpeechForConditionalGeneration GraniteSpeechPlusForConditionalGeneration GteModel GteNewModel H2OVLChatModel
      HCXVisionV2ForCausalLM HYV3ForCausalLM HYV4ForCausalLM HfMoondream HrmTextForCausalLM HunYuanDenseV1ForCausalLM
      HunYuanMoEV1ForCausalLM HunYuanVLForConditionalGeneration HyperCLOVAXForCausalLM IQuestCoderForCausalLM
      IQuestLoopCoderForCausalLM Idefics3ForConditionalGeneration InklingForCausalLM InklingForConditionalGeneration
      InternLM2ForCausalLM InternLM3ForCausalLM InternS1ForConditionalGeneration InternS1ProForConditionalGeneration
      InternS2MobiusForConditionalGeneration InternS2PreviewForConditionalGeneration InternVLChatModel
      InternVLForConditionalGeneration IsaacForConditionalGeneration Jais2ForCausalLM JambaForCausalLM JinaEmbeddingsV5Model
      K2HorizonForCausalLM KananaVForConditionalGeneration KeyeForConditionalGeneration KeyeVL1_5ForConditionalGeneration
      KimiK25ForConditionalGeneration KimiK3ForConditionalGeneration KimiLinearForCausalLM KimiVLForConditionalGeneration
      LLaMAForCausalLM LagunaForCausalLM Lfm2ForCausalLM Lfm2MoeForCausalLM Lfm2VlForConditionalGeneration
      LightOnOCRForConditionalGeneration Llama4ForCausalLM Llama4ForConditionalGeneration LlamaBidirectionalModel LlamaForCausalLM
      LlamaModel LlamaNemotronVLModel Llama_Nemotron_Nano_VL LlavaForConditionalGeneration LlavaNextForConditionalGeneration
      LlavaNextVideoForConditionalGeneration LlavaOnevision2ForConditionalGeneration LlavaOnevisionForConditionalGeneration
      LongcatFlashForCausalLM LongcatFlashNgramForCausalLM Mamba2ForCausalLM MambaForCausalLM MellumForCausalLM MiDashengLMModel
      MiMoForCausalLM MiMoV2FlashForCausalLM MiMoV2ForCausalLM MiMoV2OmniForCausalLM MiniCPM3ForCausalLM MiniCPMForCausalLM
      MiniCPMO MiniCPMV MiniCPMV4_6ForConditionalGeneration MiniCPMV4_7ForConditionalGeneration MiniMaxM2ForCausalLM
      MiniMaxM3SparseForCausalLM MiniMaxM3SparseForConditionalGeneration Ministral3ForCausalLM Mistral3ForConditionalGeneration
      MistralForCausalLM MistralLarge3ForCausalLM MistralModel MixtralForCausalLM ModernBertModel Molmo2ForConditionalGeneration
      MolmoForCausalLM Moondream3ForCausalLM MoonshotKimiaForCausalLM MossAudioModel MossTranscribeDiarizeForConditionalGeneration
      MuseGlimmerForCausalLM MuseGlimmerForConditionalGeneration NVLM_D NanbeigeForCausalLM NemotronForCausalLM
      NemotronHForCausalLM NemotronHPuzzleForCausalLM NemotronH_Nano_Omni_Reasoning_V3 NemotronH_Nano_VL_V2
      NemotronH_Omni_Reasoning_V3 NemotronH_Super_Omni_Reasoning_V3 NemotronParseForConditionalGeneration NomicBertModel
      OPTForCausalLM Olmo2ForCausalLM Olmo3ForCausalLM OlmoForCausalLM OlmoHybridForCausalLM OlmoeForCausalLM
      OpenCUAForConditionalGeneration OpenPanguVLForConditionalGeneration OpenVLAForActionPrediction OrionForCausalLM Ovis Ovis2_5
      Ovis2_6ForCausalLM Ovis2_6_MoeForCausalLM PaddleOCRVLForConditionalGeneration PaliGemmaForConditionalGeneration
      PanguEmbeddedForCausalLM PanguProMoEV2ForCausalLM PanguUltraMoEForCausalLM Param2MoEForCausalLM Phi3ForCausalLM
      Phi3VForCausalLM Phi4ForCausalLMV Phi4MMForCausalLM PhiForCausalLM PhiMoEForCausalLM PixtralForConditionalGeneration
      Plamo3ForCausalLM QianfanOCRForConditionalGeneration Qwen2AudioForConditionalGeneration Qwen2ForCausalLM Qwen2Model
      Qwen2MoeForCausalLM Qwen2VLForConditionalGeneration Qwen2_5OmniForConditionalGeneration Qwen2_5OmniModel
      Qwen2_5_VLForConditionalGeneration Qwen3ASRForConditionalGeneration Qwen3ASRRealtimeGeneration Qwen3ForCausalLM
      Qwen3MoeForCausalLM Qwen3NextForCausalLM Qwen3OmniMoeForConditionalGeneration Qwen3VLForConditionalGeneration
      Qwen3VLMoeForConditionalGeneration Qwen3_5ForCausalLM Qwen3_5ForConditionalGeneration Qwen3_5MoeForCausalLM
      Qwen3_5MoeForConditionalGeneration Qwen4ExpForCausalLM Qwen4ExpForConditionalGeneration RForConditionalGeneration
      Rnj1ForCausalLM RobertaForMaskedLM RobertaModel SarvamMLAForCausalLM SarvamMoEForCausalLM SeedOssForCausalLM SiglipModel
      SkyworkR1VChatModel SmolLM3ForCausalLM SmolVLMForConditionalGeneration SolarForCausalLM StableLmForCausalLM
      Starcoder2ForCausalLM Step1ForCausalLM Step3TextForCausalLM Step3VLForConditionalGeneration Step3p5ForCausalLM
      Step3p7ForConditionalGeneration StepVLForConditionalGeneration TeleChat2ForCausalLM TeleChat3ForCausalLM TeleFLMForCausalLM
      Terratorch UltravoxModel UnlimitedOCRForCausalLM VaultGemmaForCausalLM VibeVoiceAsrForConditionalGeneration
      VoxtralForConditionalGeneration VoxtralRealtimeGeneration VoyageQwen3BidirectionalEmbedModel WhisperForConditionalGeneration
      XLMRobertaModel Zamba2ForCausalLM
    `),
    fallback: words(`
      AXK2ForCausalLM AriaTextForCausalLM AyaVisionForConditionalGeneration BambaForCausalLM BartForCausalLM BertGenerationDecoder
      BertLMHeadModel BigBirdForCausalLM BigBirdPegasusForCausalLM BioGptForCausalLM BitNetForCausalLM BlenderbotForCausalLM
      BlenderbotSmallForCausalLM BlipForConditionalGeneration BltForCausalLM CTRLLMHeadModel CamembertForCausalLM
      ChameleonForConditionalGeneration CodeGenForCausalLM CohereCompassForCausalLM Cosmos3OmniForConditionalGeneration
      CpmAntForCausalLM Data2VecTextForCausalLM DeepseekOcr2ForConditionalGeneration DeepseekVLForConditionalGeneration
      DeepseekVLHybridForConditionalGeneration DiffLlamaForCausalLM DogeForCausalLM Dots1ForCausalLM ElectraForCausalLM
      Emu3ForCausalLM ErnieForCausalLM EvollaForProteinText2Text FastVlmForConditionalGeneration Florence2ForConditionalGeneration
      FunAsrNanoForConditionalGeneration FuyuForCausalLM GPTNeoForCausalLM GPTNeoXJapaneseForCausalLM Gemma4AssistantForCausalLM
      Gemma4UnifiedAssistantForCausalLM Gemma4UnifiedForCausalLM GitForCausalLM Glm46VForConditionalGeneration
      GotOcr2ForConditionalGeneration HeliumForCausalLM HyperCLOVAXVisionV2ForConditionalGeneration
      Idefics2ForConditionalGeneration IdeficsForVisionText2Text InstructBlipForConditionalGeneration
      InstructBlipVideoForConditionalGeneration JanusForConditionalGeneration JetMoeForCausalLM Kimi_K25ForConditionalGeneration
      Kosmos2ForConditionalGeneration Kosmos2_5ForConditionalGeneration KyutaiSpeechToTextForConditionalGeneration
      LightOnOcrForConditionalGeneration MBartForCausalLM MarianForCausalLM MegatronBertForCausalLM MiniMaxForCausalLM
      MiniMaxM3VLForCausalLM MinistralForCausalLM Mistral4ForCausalLM MllamaForCausalLM MllamaForConditionalGeneration
      ModernBertDecoderForCausalLM MoshiForCausalLM MptForCausalLM MusicgenForCausalLM MusicgenMelodyForCausalLM MvpForCausalLM
      NanoChatForCausalLM OpenAIGPTLMHeadModel Ovis2ForConditionalGeneration PI0ForConditionalGeneration PLBartForCausalLM
      PPFormulaNetForConditionalGeneration PegasusForCausalLM PerceptionLMForConditionalGeneration PersimmonForCausalLM
      Phi4MultimodalForCausalLM PhimoeForCausalLM Pix2StructForConditionalGeneration ProphetNetForCausalLM
      Qwen2_5OmniThinkerForConditionalGeneration Qwen3OmniMoeThinkerForConditionalGeneration RecurrentGemmaForCausalLM
      ReformerModelWithLMHead RemBertForCausalLM RoCBertForCausalLM RoFormerForCausalLM RobertaForCausalLM
      RobertaPreLayerNormForCausalLM RwkvForCausalLM SolarOpenForCausalLM T5Gemma2ForConditionalGeneration TrOCRForCausalLM
      UdopForConditionalGeneration VideoLlama3ForConditionalGeneration VideoLlavaForConditionalGeneration
      VipLlavaForConditionalGeneration VisionEncoderDecoderModel VoxtralRealtimeForConditionalGeneration WhisperForCausalLM
      XGLMForCausalLM XLMRobertaForCausalLM XLMRobertaXLForCausalLM XLMWithLMHeadModel XLNetLMHeadModel XmodForCausalLM
      YoutuForCausalLM ZambaForCausalLM ZayaForCausalLM xLSTMForCausalLM
    `),
  },
};

/**
 * Model types in llama.cpp build b13681 (src/llama-arch.cpp), without those that by name are encoders,
 * speech, helpers for another model, or keep no cache.
 */
export const LLAMACPP_TYPES = words(`
  llama llama4 deci falcon grok gpt2 gptj gptneox mpt baichuan starcoder refact bloom stablelm qwen qwen2 qwen2moe qwen2vl qwen3
  aion flint qwen3moe clover_moe qwen3next qwen3vl qwen3vlmoe qwen35 qwen35moe qwen4exp phi2 phi3 phimoe plamo plamo2 plamo3
  codeshell orion internlm2 minicpm minicpm3 gemma gemma2 gemma3 gemma3n gemma4 starcoder2 maple jamba falcon-h1 xverse command-r
  cohere2 cohere2moe dbrx olmo olmo2 olmoe muse-glimmer muse-spark openelm arctic deepseek deepseek2 deepseek32 deepseek4 deepseek41
  xing4_0 chatglm glm4 glm4moe glm-dsa bitnet jais jais2 nemotron nemotron_h nemotron_h_moe metis16 exaone exaone4 exaone-moe
  granite granitemoe granitehybrid graniteswitch granite_swa chameleon plm bailingmoe bailingmoe2 bailingmoe3 dots1 dots3note arcee
  afmoe minicpm5_moe laguna ernie4_5 ernie4_5-moe hunyuan-moe hunyuan-dense hunyuan_vl hy_v3 hy_v4 hy_v4_flash smollm3 gpt-oss lfm2
  lfm2moe lfm3 quark zaya1 smallthinker seed_oss grovemoe apertus minimax-01 minimax-m2 minimax-m3 cogvlm pangu-embedded mistral3
  mistral4 mistral-large4 nemochonk mimo2 step35 spark2_5 maincoder maion-coder kimi-linear kimi-k3 kimi-k31 raon1 glm5-next talkie
  mellum nanbeige k2-horizon beam ergo bienenelfe1 kolibri1 ricursive inkling2 inkling2_loop domynedge
`);
