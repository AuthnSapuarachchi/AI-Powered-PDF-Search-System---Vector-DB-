package com.smart_search.smart_search;

import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.document.Document;
import org.springframework.ai.reader.pdf.PagePdfDocumentReader;
import org.springframework.ai.transformer.splitter.TokenTextSplitter;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.core.io.InputStreamResource;
import org.springframework.core.io.Resource;

import java.io.IOException;
import java.io.InputStream;
import java.util.List;
import java.util.stream.Collectors;

@RestController
@RequestMapping("/api/ai")
public class SmartSearchController {
    private final VectorStore vectorStore;
    private final ChatModel chatModel;

    public SmartSearchController(VectorStore vectorStore, ChatModel chatModel) {
        this.vectorStore = vectorStore;
        this.chatModel = chatModel;
    }

    // --- NEW: PDF Ingestion Endpoint ---
    @PostMapping("/upload")
    public String uploadPdf(@RequestParam("file") MultipartFile file) throws IOException {

        // 1. Load the PDF
        Resource pdfResource = new InputStreamResource(file.getInputStream());

        // 2. Read the PDF (Page by Page)
        var pdfReader = new PagePdfDocumentReader(pdfResource);
        List<Document> documents = pdfReader.get();

        // 3. "Chunk" the text (CRITICAL STEP)
        // You cannot send 100 pages to AI at once. You must break it into small pieces.
        // We split it into chunks of roughly 1000 tokens (words).
        var textSplitter = new TokenTextSplitter();
        List<Document> splitDocuments = textSplitter.apply(documents);

        // 4. Save chunks to Vector DB
        vectorStore.add(splitDocuments);

        return "✅ PDF Processed! Split into " + splitDocuments.size() + " chunks.";
    }

    @GetMapping("/ask")
    public String askQuestion(@RequestParam String query) {
        // 1. Retrieve relevant chunks
        List<Document> similarDocs = vectorStore.similaritySearch(query);

        // 2. Extract content AND metadata (Source filenames)
        String information = similarDocs.stream()
                .map(doc -> {
                    // FIX 1: Use .getContent() to get the actual text
                    String text = doc.getContent();

                    // FIX 2: Safety check. If "file_name" is missing, say "Unknown"
                    String filename = (String) doc.getMetadata().getOrDefault("file_name", "Unknown Source");

                    return "Content: " + text + "\nSource: " + filename;
                })
                .collect(Collectors.joining("\n\n"));

        // 3. Prompt Engineering with Citations
        String prompt = """
                You are a smart assistant for IFS documentation.
                Answer the question based ONLY on the provided Information.
                
                IMPORTANT: You must cite the source file name if available.
                
                Information:
                %s
                
                Question:
                %s
                """.formatted(information, query);

        return chatModel.call(prompt);
    }
}
