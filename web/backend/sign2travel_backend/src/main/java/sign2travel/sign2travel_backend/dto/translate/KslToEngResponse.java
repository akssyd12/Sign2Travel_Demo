package sign2travel.sign2travel_backend.dto.translate;

import java.util.List;

public class KslToEngResponse {

    private List<String> glossSequence;
    private String koreanText;
    private String englishText;
    private Double confidence;

    public KslToEngResponse() {}

    public KslToEngResponse(List<String> glossSequence, String koreanText,
                            String englishText, Double confidence) {
        this.glossSequence = glossSequence;
        this.koreanText = koreanText;
        this.englishText = englishText;
        this.confidence = confidence;
    }

    public List<String> getGlossSequence() { return glossSequence; }
    public void setGlossSequence(List<String> glossSequence) { this.glossSequence = glossSequence; }

    public String getKoreanText() { return koreanText; }
    public void setKoreanText(String koreanText) { this.koreanText = koreanText; }

    public String getEnglishText() { return englishText; }
    public void setEnglishText(String englishText) { this.englishText = englishText; }

    public Double getConfidence() { return confidence; }
    public void setConfidence(Double confidence) { this.confidence = confidence; }
}
