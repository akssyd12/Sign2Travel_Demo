package sign2travel.sign2travel_backend.service;

import org.springframework.stereotype.Service;
import sign2travel.sign2travel_backend.dto.request.EngToSignRequest;
import sign2travel.sign2travel_backend.dto.response.EngToSignResponse;
import sign2travel.sign2travel_backend.exception.ApiException;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Service
public class EngToSignService {

    private final PythonAiService pythonAiService;
    private final TranslationLogService translationLogService;

    public EngToSignService(
            PythonAiService pythonAiService,
            TranslationLogService translationLogService
    ) {
        this.pythonAiService = pythonAiService;
        this.translationLogService = translationLogService;
    }

    public EngToSignResponse translate(EngToSignRequest req) {

        String inputType = req.getInputType();
        if (inputType == null || inputType.isBlank()) {
            throw new ApiException("[ENG2SIGN] inputType is required");
        }

        if ("TEXT".equalsIgnoreCase(inputType)
                && (req.getText() == null || req.getText().isBlank())) {
            throw new ApiException("[ENG2SIGN] text is required when inputType=TEXT");
        }

        Map<String, Object> data = new HashMap<>();
        data.put("inputType", inputType);

        if (req.getText() != null) data.put("text", req.getText());
        if (req.getVoiceUrl() != null) data.put("voiceUrl", req.getVoiceUrl());

        Map<String, Object> res = pythonAiService.send("eng2sign", data);

        Object successObj = res.get("success");
        if (!(successObj instanceof Boolean) || !((Boolean) successObj)) {
            String message = (String) res.getOrDefault("message", "AI worker error");
            String code = (String) res.getOrDefault("errorCode", "UNKNOWN");
            throw new ApiException("[ENG2SIGN] " + code + " - " + message);
        }

        @SuppressWarnings("unchecked")
        Map<String, Object> result = (Map<String, Object>) res.get("result");
        if (result == null) {
            throw new ApiException("[ENG2SIGN] result is null from AI worker");
        }

        String koreanIntermediate = (String) result.get("koreanIntermediate");

        @SuppressWarnings("unchecked")
        List<String> glossTokens = (List<String>) result.get("glossTokens");

        String videoUrl = (String) result.get("videoUrl");
        String requestId = (String) res.get("requestId");

        EngToSignResponse dto = new EngToSignResponse();
        dto.setKoreanIntermediate(koreanIntermediate);
        dto.setGlossTokens(glossTokens);
        dto.setVideoUrl(videoUrl);
        dto.setRequestId(requestId);

        // ✅ 로그 저장 (실패해도 메인 응답은 계속)
        translationLogService.log(
                "ENG_TO_KSL",
                inputType,
                req,
                dto,
                null
        );

        return dto;
    }
}
