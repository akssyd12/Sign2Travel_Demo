package sign2travel.sign2travel_backend.service;

import jakarta.annotation.PostConstruct;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;
import sign2travel.sign2travel_backend.dto.translate.KslToEngRequest;
import sign2travel.sign2travel_backend.dto.translate.KslToEngResponse;
import sign2travel.sign2travel_backend.exception.ApiException;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.*;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.concurrent.atomic.AtomicLong;

@Service
public class TranslationService {

    private final PythonAiService pythonAiService;
    private final TranslationLogService translationLogService;

    @Value("${upload.sign-video-dir:/home/t25331/v0.5src/videos/uploads}")
    private String signVideoDir;

    // ✅ 업로드 파일 순번 (참고용) - 실제 다음 번호는 "매 업로드마다 폴더 스캔"으로 결정
    private static final AtomicLong UPLOAD_SEQ = new AtomicLong(0);
    private static final Pattern UPLOAD_NAME_PATTERN = Pattern.compile("^ksl_(\\d{6,})\\..+$");

    public TranslationService(
            PythonAiService pythonAiService,
            TranslationLogService translationLogService
    ) {
        this.pythonAiService = pythonAiService;
        this.translationLogService = translationLogService;
    }

    // ✅ 서버 부팅 시 uploads 폴더 스캔해서 마지막 번호를 기억 (부팅 로그/초기값용)
    @PostConstruct
    public void initUploadSequence() {
        try {
            Path baseDir = Paths.get(signVideoDir).toAbsolutePath().normalize();
            Files.createDirectories(baseDir);

            long max = scanMaxUploadIndex(baseDir);
            UPLOAD_SEQ.set(max);

            System.out.println("[TranslationService] Upload sequence initialized. max=" + max + " dir=" + baseDir);
        } catch (Exception e) {
            // 스캔 실패해도 업로드는 가능하게 (0부터 시작)
            System.out.println("[TranslationService] Upload sequence init failed: " + e.getMessage());
        }
    }

    /**
     * uploads 폴더에서 ksl_000001.mp4 같은 파일명을 전부 읽어서,
     * 현재 존재하는 최대 인덱스를 반환
     */
    private long scanMaxUploadIndex(Path baseDir) {
        long max = 0;
        try (DirectoryStream<Path> stream = Files.newDirectoryStream(baseDir)) {
            for (Path p : stream) {
                String name = p.getFileName().toString();
                Matcher m = UPLOAD_NAME_PATTERN.matcher(name);
                if (m.matches()) {
                    long n = Long.parseLong(m.group(1));
                    if (n > max) max = n;
                }
            }
        } catch (IOException e) {
            // 상위에서 처리
            throw new RuntimeException(e);
        }
        return max;
    }

    /**
     * ✅ 핵심: "매 업로드마다" 폴더를 스캔해서 max를 최신화한 뒤,
     * 다음 번호(max+1)를 반환
     *
     * 동시 업로드 레이스를 줄이기 위해 synchronized 처리
     */
    private synchronized long nextUploadIndexByScanning(Path baseDir) {
        long max = 0;
        try {
            max = scanMaxUploadIndex(baseDir);
            UPLOAD_SEQ.set(max);
            return UPLOAD_SEQ.incrementAndGet(); // max + 1
        } catch (Exception e) {
            // 스캔이 실패하면 최소한 업로드가 멈추지 않게 기존 seq로 진행
            return UPLOAD_SEQ.incrementAndGet();
        }
    }

    public KslToEngResponse kslToEng(KslToEngRequest request) {

        Map<String, Object> data = new HashMap<>();
        data.put("sessionId", request.getSessionId());
        data.put("keypoints", request.getKeypoints());
        data.put("fps", request.getFps());

        Map<String, Object> res = pythonAiService.send("sign2text", data);

        Object successObj = res.get("success");
        if (!(successObj instanceof Boolean) || !((Boolean) successObj)) {
            String message = (String) res.getOrDefault("message", "AI worker error");
            String code = (String) res.getOrDefault("errorCode", "UNKNOWN");
            throw new ApiException("[KSL2ENG] " + code + " - " + message);
        }

        @SuppressWarnings("unchecked")
        Map<String, Object> result = (Map<String, Object>) res.get("result");
        if (result == null) {
            throw new ApiException("[KSL2ENG] result is null from AI worker");
        }

        @SuppressWarnings("unchecked")
        List<String> glossSeq = (List<String>) result.get("koreanTokens");
        String koreanText = (String) result.get("koreanSentence");
        String englishText = (String) result.get("englishSentence");
        Number confNum = (Number) result.get("confidence");
        double confidence = confNum != null ? confNum.doubleValue() : 0.0;

        KslToEngResponse dto = new KslToEngResponse(
                glossSeq,
                koreanText,
                englishText,
                confidence
        );

        translationLogService.log(
                "KSL_TO_ENG",
                "KEYPOINT",
                request,
                dto,
                confidence
        );

        return dto;
    }

    public KslToEngResponse kslVideoToEng(
            MultipartFile file,
            String sessionId,
            String scenarioType
    ) throws IOException {

        if (file == null || file.isEmpty()) {
            throw new ApiException("[KSL_VIDEO2ENG] file is required");
        }

        Path baseDir = Paths.get(signVideoDir).toAbsolutePath().normalize();
        Files.createDirectories(baseDir);

        String originalName = file.getOriginalFilename();
        String ext = ".mp4";
        if (originalName != null && originalName.contains(".")) {
            String candidate = originalName.substring(originalName.lastIndexOf("."));
            if (candidate.length() <= 10) ext = candidate;
        }

        // ✅ 핵심 변경: 업로드할 때마다 폴더 스캔 -> 마지막 번호(max) 기반으로 다음 번호 생성
        // ✅ 동시 업로드로 파일명 충돌 가능성까지 고려해서, 이미 존재하면 재시도
        Path target;
        String storedName;
        int retries = 5;

        while (true) {
            long idx = nextUploadIndexByScanning(baseDir);
            storedName = String.format("ksl_%06d%s", idx, ext);
            target = baseDir.resolve(storedName);

            // Files.copy는 기본이 "이미 파일이 있으면 예외"라서 충돌 방지에 좋음
            try (InputStream in = file.getInputStream()) {
                Files.copy(in, target); // FileAlreadyExistsException 발생 가능
                break; // 성공
            } catch (FileAlreadyExistsException e) {
                retries--;
                if (retries <= 0) {
                    throw new ApiException("[KSL_VIDEO2ENG] failed to allocate unique filename after retries");
                }
                // 재시도: 다시 폴더 스캔해서 다음 번호로 시도
            }
        }

        Map<String, Object> data = new HashMap<>();
        data.put("videoPath", target.toString());
        if (sessionId != null) data.put("sessionId", sessionId);
        if (scenarioType != null) data.put("scenarioType", scenarioType);

        Map<String, Object> res = pythonAiService.send("signVideo2text", data);

        Object successObj = res.get("success");
        if (!(successObj instanceof Boolean) || !((Boolean) successObj)) {
            String message = (String) res.getOrDefault("message", "AI worker error");
            String code = (String) res.getOrDefault("errorCode", "UNKNOWN");
            throw new ApiException("[KSL_VIDEO2ENG] " + code + " - " + message);
        }

        @SuppressWarnings("unchecked")
        Map<String, Object> result = (Map<String, Object>) res.get("result");
        if (result == null) {
            throw new ApiException("[KSL_VIDEO2ENG] result is null from AI worker");
        }

        @SuppressWarnings("unchecked")
        List<String> glossSeq = (List<String>) result.get("koreanTokens");
        String koreanText = (String) result.get("koreanSentence");
        String englishText = (String) result.get("englishSentence");
        Number confNum = (Number) result.get("confidence");
        double confidence = confNum != null ? confNum.doubleValue() : 0.0;

        KslToEngResponse dto = new KslToEngResponse(
                glossSeq,
                koreanText,
                englishText,
                confidence
        );

        Map<String, Object> inputLog = new HashMap<>();
        inputLog.put("sessionId", sessionId);
        inputLog.put("scenarioType", scenarioType);
        inputLog.put("storedPath", target.toString());
        inputLog.put("originalName", originalName);

        translationLogService.log(
                "KSL_TO_ENG",
                "VIDEO",
                inputLog,
                dto,
                confidence
        );

        return dto;
    }
}
