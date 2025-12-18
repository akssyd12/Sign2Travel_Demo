package sign2travel.sign2travel_backend.dto.response;

import java.util.List;

public class EngToSignResponse {

    private String koreanIntermediate;     // LLM이 만든 중간 한국어 문장
    private List<String> glossTokens;      // 수어 글로스 리스트
    private String videoUrl;               // 🔥 서버가 생성한 영상 URL
    private String requestId;

    public String getKoreanIntermediate() {
        return koreanIntermediate;
    }

    public void setKoreanIntermediate(String koreanIntermediate) {
        this.koreanIntermediate = koreanIntermediate;
    }

    public List<String> getGlossTokens() {
        return glossTokens;
    }

    public void setGlossTokens(List<String> glossTokens) {
        this.glossTokens = glossTokens;
    }

    public String getVideoUrl() {
        return videoUrl;
    }

    public void setVideoUrl(String videoUrl) {
        this.videoUrl = videoUrl;
    }

    public String getRequestId() {
        return requestId;
    }

    public void setRequestId(String requestId) {
        this.requestId = requestId;
    }
}