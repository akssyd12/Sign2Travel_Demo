package sign2travel.sign2travel_backend.domain.translation;

import jakarta.persistence.*;
import java.time.LocalDateTime;

@Entity
@Table(name = "translation_log")
public class TranslationLog {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    private String direction;    // "KSL_TO_ENG" / "ENG_TO_KSL"
    private String inputType;    // "KEYPOINT" / "TEXT" 등

    @Lob
    private String inputPayload; // 요청 본문(raw json or text)

    @Lob
    private String outputPayload; // 응답 본문(raw json)

    private Double confidence;

    private LocalDateTime createdAt;

    @PrePersist
    public void onCreate() {
        this.createdAt = LocalDateTime.now();
    }

    // === getter / setter 추가 ===

    public Long getId() {
        return id;
    }

    public String getDirection() {
        return direction;
    }

    public void setDirection(String direction) {
        this.direction = direction;
    }

    public String getInputType() {
        return inputType;
    }

    public void setInputType(String inputType) {
        this.inputType = inputType;
    }

    public String getInputPayload() {
        return inputPayload;
    }

    public void setInputPayload(String inputPayload) {
        this.inputPayload = inputPayload;
    }

    public String getOutputPayload() {
        return outputPayload;
    }

    public void setOutputPayload(String outputPayload) {
        this.outputPayload = outputPayload;
    }

    public Double getConfidence() {
        return confidence;
    }

    public void setConfidence(Double confidence) {
        this.confidence = confidence;
    }

    public LocalDateTime getCreatedAt() {
        return createdAt;
    }
}
