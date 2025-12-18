package sign2travel.sign2travel_backend.dto.request;

public class EngToSignRequest {

    // "TEXT" 또는 "VOICE" 같은 값 사용 예정
    private String inputType;
    private String text;      // inputType == TEXT일 때 사용
    private String voiceUrl;  // inputType == VOICE일 때 사용 (옵션)

    public String getInputType() {
        return inputType;
    }

    public void setInputType(String inputType) {
        this.inputType = inputType;
    }

    public String getText() {
        return text;
    }

    public void setText(String text) {
        this.text = text;
    }

    public String getVoiceUrl() {
        return voiceUrl;
    }

    public void setVoiceUrl(String voiceUrl) {
        this.voiceUrl = voiceUrl;
    }
}
