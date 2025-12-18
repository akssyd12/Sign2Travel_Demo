package sign2travel.sign2travel_backend.service;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.stereotype.Service;
import sign2travel.sign2travel_backend.domain.translation.TranslationLog;
import sign2travel.sign2travel_backend.repository.TranslationLogRepository;

@Service
public class TranslationLogService {

    private final TranslationLogRepository translationLogRepository;
    private final ObjectMapper objectMapper;

    public TranslationLogService(TranslationLogRepository translationLogRepository,
                                 ObjectMapper objectMapper) {
        this.translationLogRepository = translationLogRepository;
        this.objectMapper = objectMapper;
    }

    /**
     * 공통 로그 저장 메서드
     * @param direction   "ENG_TO_KSL" / "KSL_TO_ENG"
     * @param inputType   "TEXT", "KEYPOINT" 등
     * @param inputObj    요청 객체 (DTO or Map)
     * @param outputObj   응답 객체 (DTO or Map)
     * @param confidence  신뢰도 (없으면 null)
     */
    public void log(String direction,
                    String inputType,
                    Object inputObj,
                    Object outputObj,
                    Double confidence) {

        try {
            String inputJson = toJsonSafe(inputObj);
            String outputJson = toJsonSafe(outputObj);

            TranslationLog log = new TranslationLog();
            log.setDirection(direction);
            log.setInputType(inputType);
            log.setInputPayload(inputJson);
            log.setOutputPayload(outputJson);
            log.setConfidence(confidence);

            translationLogRepository.save(log);
        } catch (Exception e) {
            // 로그 저장 실패했다고 번역 자체를 터뜨리면 안 되니까, 여기선 조용히 에러만 출력
            System.err.println("[TranslationLogService] Failed to save log: " + e.getMessage());
            e.printStackTrace();
        }
    }

    private String toJsonSafe(Object obj) {
        if (obj == null) return null;
        try {
            return objectMapper.writeValueAsString(obj);
        } catch (JsonProcessingException e) {
            // 만약 직렬화 안 되면, toString()으로라도 남기기
            return String.valueOf(obj);
        }
    }
}
